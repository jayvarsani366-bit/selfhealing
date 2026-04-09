"""
Hardware Integration — ESP32 Connector
Handles MQTT communication with ESP32 + DHT11 + MQ-2 hardware.

Hardware Map:
  ESP32 CP2102 ← WiFi → MQTT broker (localhost)
  DHT11        ← ESP32 GPIO → temperature + humidity readings
  MQ-2         ← ESP32 ADC  → gas/smoke level readings
  Relay Module ← ESP32 GPIO → physical actuator control (healing action)
  Buzzer       ← ESP32 GPIO → local alert output
"""

import json
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from src.utils.logger import setup_logger

logger = setup_logger("esp32_connector")

# Try importing paho-mqtt (optional — only needed with real hardware)
try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False
    logger.warning("paho-mqtt not installed. Hardware mode disabled. Run: pip install paho-mqtt")


class ESP32SensorData:
    """Represents a reading from the ESP32 sensor node."""

    def __init__(self):
        self.device_id: str = "esp32_node_1"
        self.temperature: float = 25.0          # DHT11 temperature (°C)
        self.humidity: float = 60.0             # DHT11 humidity (%)
        self.gas_level: int = 0                 # MQ-2 analog ADC value (0-4095)
        self.gas_detected: bool = False         # MQ-2 digital output
        self.relay_state: bool = False          # Relay on/off
        self.buzzer_state: bool = False         # Buzzer on/off
        self.wifi_rssi: int = -60               # WiFi signal strength (dBm)
        self.timestamp: float = 0.0
        self.uptime_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device_id": self.device_id,
            "temperature": self.temperature,
            "humidity": self.humidity,
            "gas_level": self.gas_level,
            "gas_detected": self.gas_detected,
            "relay_state": self.relay_state,
            "buzzer_state": self.buzzer_state,
            "wifi_rssi": self.wifi_rssi,
            "timestamp": self.timestamp,
            "uptime_ms": self.uptime_ms,
        }

    def to_network_device_state(self, config: Dict) -> Dict[str, Any]:
        """
        Convert ESP32 sensor reading to the standard device state format
        used by the self-healing engine.
        """
        hw_cfg = config.get("hardware", {})
        thresholds = hw_cfg.get("sensor_thresholds", {})
        dht_thresh = thresholds.get("dht11", {})
        mq2_thresh = thresholds.get("mq2", {})

        temp_high = dht_thresh.get("temperature_high", 40.0)
        hum_high = dht_thresh.get("humidity_high", 85.0)
        gas_thresh = mq2_thresh.get("gas_threshold", 400)

        # Detect fault type from sensor readings
        fault_type = 0
        if self.temperature > temp_high:
            fault_type = 1   # DEVICE_OVERHEATING
        elif self.gas_level > gas_thresh or self.gas_detected:
            fault_type = 6   # DATA_INJECTION (environmental anomaly)
        elif self.humidity > hum_high:
            fault_type = 9   # SENSOR_DRIFT

        # Map sensor data to the 20-feature format
        cpu_equiv = min(100, (self.gas_level / 4095) * 100)    # Gas as CPU proxy
        temp_norm = self.temperature

        return {
            "device_id": self.device_id,
            "name": f"ESP32_{self.device_id}",
            "type": "iot_sensor",
            "status": "fault" if fault_type > 0 else "online",
            "protocol": "mqtt",
            "ip_address": "192.168.1.100",
            "cpu_usage": cpu_equiv,
            "memory_usage": self.humidity,      # Humidity as memory proxy
            "temperature": temp_norm,
            "uptime": self.uptime_ms / 1000.0,
            "fault_type": fault_type,
            "sensor_data": {
                "temperature": self.temperature,
                "humidity": self.humidity,
                "gas_level": float(self.gas_level),
            },
            "num_neighbors": 1,
        }


class ESP32Connector:
    """
    MQTT-based connector for ESP32 hardware node.

    Usage:
        connector = ESP32Connector(config)
        connector.start()
        # ... data flows in via callbacks
        connector.send_heal_command("relay_off")
        connector.stop()
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        hw_cfg = config.get("hardware", {})
        mqtt_cfg = hw_cfg.get("mqtt", {})

        self.broker_host = mqtt_cfg.get("broker_host", "localhost")
        self.broker_port = mqtt_cfg.get("broker_port", 1883)
        self.username = mqtt_cfg.get("username", "")
        self.password = mqtt_cfg.get("password", "")

        self.sensor_topic = mqtt_cfg.get("topics", {}).get("sensor_data", "scada/esp32/sensors")
        self.status_topic = mqtt_cfg.get("topics", {}).get("device_status", "scada/esp32/status")
        self.heal_topic = mqtt_cfg.get("healing_command_topic", "scada/commands/heal")
        self.relay_topic = mqtt_cfg.get("relay_topic", "scada/commands/relay")

        self.latest_data: Optional[ESP32SensorData] = None
        self.data_history: List[ESP32SensorData] = []
        self.is_connected: bool = False
        self._client = None
        self._callbacks: List[Callable] = []
        self._lock = threading.Lock()

        logger.info(f"ESP32Connector configured for {self.broker_host}:{self.broker_port}")

    def on_data_received(self, callback: Callable[[ESP32SensorData], None]) -> None:
        """Register a callback to be called when new sensor data arrives."""
        self._callbacks.append(callback)

    def start(self) -> bool:
        """Start MQTT connection and subscribe to sensor topics."""
        if not MQTT_AVAILABLE:
            logger.error("paho-mqtt not available. Install: pip install paho-mqtt")
            return False

        try:
            self._client = mqtt.Client(client_id="scada_healing_engine")
            if self.username:
                self._client.username_pw_set(self.username, self.password)

            self._client.on_connect = self._on_connect
            self._client.on_message = self._on_message
            self._client.on_disconnect = self._on_disconnect

            self._client.connect(self.broker_host, self.broker_port, keepalive=60)
            self._client.loop_start()
            logger.info(f"ESP32 MQTT connector started → {self.broker_host}:{self.broker_port}")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to MQTT broker: {e}")
            logger.info("Make sure Mosquitto is running: mosquitto -v")
            return False

    def stop(self) -> None:
        """Stop MQTT connection."""
        if self._client:
            self._client.loop_stop()
            self._client.disconnect()
        self.is_connected = False
        logger.info("ESP32 connector stopped")

    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self.is_connected = True
            client.subscribe(self.sensor_topic)
            client.subscribe(self.status_topic)
            logger.info(f"✅ Connected to MQTT broker. Subscribed to {self.sensor_topic}")
        else:
            logger.error(f"MQTT connection failed with code {rc}")

    def _on_disconnect(self, client, userdata, rc):
        self.is_connected = False
        logger.warning(f"MQTT disconnected (rc={rc})")

    def _on_message(self, client, userdata, msg):
        """Process incoming ESP32 sensor message."""
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            data = ESP32SensorData()
            data.device_id = payload.get("device_id", "esp32_node_1")
            data.temperature = float(payload.get("temperature", 25.0))
            data.humidity = float(payload.get("humidity", 60.0))
            data.gas_level = int(payload.get("gas_level", 0))
            data.gas_detected = bool(payload.get("gas_detected", False))
            data.relay_state = bool(payload.get("relay_state", False))
            data.buzzer_state = bool(payload.get("buzzer_state", False))
            data.wifi_rssi = int(payload.get("wifi_rssi", -60))
            data.timestamp = time.time()
            data.uptime_ms = int(payload.get("uptime_ms", 0))

            with self._lock:
                self.latest_data = data
                self.data_history.append(data)
                if len(self.data_history) > 1000:
                    self.data_history = self.data_history[-500:]

            # Fire all registered callbacks
            for cb in self._callbacks:
                try:
                    cb(data)
                except Exception as e:
                    logger.error(f"Callback error: {e}")

        except Exception as e:
            logger.error(f"Failed to parse ESP32 message: {e} | payload: {msg.payload}")

    def send_heal_command(self, action: str) -> bool:
        """
        Send healing command to ESP32.
        
        Actions mapped to physical hardware:
        - "relay_on"   → turn relay ON (e.g., restart connected device)
        - "relay_off"  → turn relay OFF
        - "buzzer_on"  → activate buzzer (alert)
        - "buzzer_off" → deactivate buzzer
        - "node_reboot"   → triggers relay cycle (power cycle)
        - "isolate_node"  → relay off (disconnect device)
        """
        if not self.is_connected:
            logger.warning("Not connected to MQTT broker")
            return False

        # Map self-healing actions to hardware commands
        hw_cmd_map = {
            "node_reboot": {"relay": "cycle", "buzzer": True, "action": "reboot"},
            "isolate_node": {"relay": "off", "buzzer": True, "action": "isolate"},
            "reroute_traffic": {"relay": "on", "buzzer": False, "action": "reroute"},
            "load_balance": {"relay": "on", "buzzer": False, "action": "load_balance"},
            "resource_reallocation": {"relay": "on", "buzzer": False, "action": "reallocate"},
            "firmware_rollback": {"relay": "cycle", "buzzer": True, "action": "firmware_rollback"},
        }

        cmd = hw_cmd_map.get(action, {"relay": "on", "buzzer": False, "action": action})
        payload = json.dumps(cmd)

        try:
            self._client.publish(self.heal_topic, payload, qos=1)
            logger.info(f"Sent heal command to ESP32: {action} → {cmd}")
            return True
        except Exception as e:
            logger.error(f"Failed to send heal command: {e}")
            return False

    def get_latest_data(self) -> Optional[ESP32SensorData]:
        with self._lock:
            return self.latest_data

    def get_data_history(self) -> List[ESP32SensorData]:
        with self._lock:
            return list(self.data_history)
