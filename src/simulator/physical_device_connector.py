"""
Physical Device Connector for SCADA/IoT Network

Provides interfaces to connect to real physical devices:
1. Modbus TCP - For PLCs, RTUs (SCADA standard protocol)
2. MQTT - For IoT sensors and actuators
3. OPC UA - For industrial automation systems
4. Serial (RS-232/RS-485) - For legacy SCADA devices

This module bridges the gap between the simulation and real hardware.

Usage:
    - For simulation mode: Use SCADANetworkSimulator
    - For physical devices: Use PhysicalDeviceConnector with proper hardware setup
"""

import json
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.utils.logger import setup_logger

logger = setup_logger("physical_device_connector")


class ModbusTCPConnector:
    """
    Connector for Modbus TCP/IP devices (PLCs, RTUs).

    Modbus TCP is the most common SCADA protocol for reading/writing
    registers on industrial controllers.

    Requirements:
        pip install pymodbus

    Physical Setup:
        1. Connect PLC/RTU to the same network as this computer
        2. Configure PLC IP address (default: 192.168.1.100)
        3. Ensure Modbus TCP port 502 is open
        4. Set the correct Unit ID (slave address)
    """

    def __init__(self, host: str = "192.168.1.100", port: int = 502,
                 unit_id: int = 1, timeout: float = 3.0):
        """
        Initialize Modbus TCP connector.

        Args:
            host: PLC/RTU IP address
            port: Modbus TCP port (default 502)
            unit_id: Modbus slave/unit ID
            timeout: Connection timeout in seconds
        """
        self.host = host
        self.port = port
        self.unit_id = unit_id
        self.timeout = timeout
        self.client = None
        self.connected = False

    def connect(self) -> bool:
        """
        Connect to the Modbus TCP device.

        Returns:
            True if connection successful
        """
        try:
            from pymodbus.client import ModbusTcpClient

            self.client = ModbusTcpClient(
                host=self.host,
                port=self.port,
                timeout=self.timeout,
            )
            self.connected = self.client.connect()

            if self.connected:
                logger.info(f"Connected to Modbus TCP device at {self.host}:{self.port}")
            else:
                logger.error(f"Failed to connect to Modbus TCP device at {self.host}:{self.port}")

            return self.connected

        except ImportError:
            logger.error(
                "pymodbus not installed. Install with: pip install pymodbus\n"
                "This is required for connecting to physical Modbus devices."
            )
            return False
        except Exception as e:
            logger.error(f"Modbus TCP connection error: {e}")
            return False

    def disconnect(self) -> None:
        """Disconnect from Modbus device."""
        if self.client:
            self.client.close()
            self.connected = False
            logger.info("Disconnected from Modbus TCP device")

    def read_holding_registers(self, address: int, count: int = 1) -> Optional[List[int]]:
        """
        Read holding registers from the device.

        Args:
            address: Starting register address
            count: Number of registers to read

        Returns:
            List of register values or None on error
        """
        if not self.connected:
            logger.error("Not connected to Modbus device")
            return None

        try:
            result = self.client.read_holding_registers(
                address=address, count=count, slave=self.unit_id
            )
            if result.isError():
                logger.error(f"Modbus read error at address {address}: {result}")
                return None
            return result.registers
        except Exception as e:
            logger.error(f"Error reading registers: {e}")
            return None

    def write_register(self, address: int, value: int) -> bool:
        """
        Write a value to a holding register.

        Args:
            address: Register address
            value: Value to write

        Returns:
            True if write successful
        """
        if not self.connected:
            logger.error("Not connected to Modbus device")
            return False

        try:
            result = self.client.write_register(
                address=address, value=value, slave=self.unit_id
            )
            if result.isError():
                logger.error(f"Modbus write error at address {address}: {result}")
                return False
            return True
        except Exception as e:
            logger.error(f"Error writing register: {e}")
            return False

    def read_input_registers(self, address: int, count: int = 1) -> Optional[List[int]]:
        """Read input registers (read-only sensor data)."""
        if not self.connected:
            return None

        try:
            result = self.client.read_input_registers(
                address=address, count=count, slave=self.unit_id
            )
            if result.isError():
                return None
            return result.registers
        except Exception as e:
            logger.error(f"Error reading input registers: {e}")
            return None

    def read_coils(self, address: int, count: int = 1) -> Optional[List[bool]]:
        """Read coil status (digital outputs)."""
        if not self.connected:
            return None

        try:
            result = self.client.read_coils(
                address=address, count=count, slave=self.unit_id
            )
            if result.isError():
                return None
            return result.bits[:count]
        except Exception as e:
            logger.error(f"Error reading coils: {e}")
            return None

    def get_device_telemetry(self) -> Dict[str, Any]:
        """
        Read common telemetry data from a PLC/RTU.

        This is a convenience method that reads typical registers.
        Adjust register addresses based on your specific PLC configuration.

        Returns:
            Dictionary of telemetry values
        """
        telemetry = {
            "connected": self.connected,
            "host": self.host,
            "timestamp": time.time(),
        }

        if not self.connected:
            return telemetry

        # Example register mapping (adjust for your PLC)
        # These are typical register addresses for industrial devices
        registers = self.read_holding_registers(address=0, count=10)
        if registers:
            telemetry["temperature"] = registers[0] / 10.0 if len(registers) > 0 else 0
            telemetry["pressure"] = registers[1] / 10.0 if len(registers) > 1 else 0
            telemetry["flow_rate"] = registers[2] / 10.0 if len(registers) > 2 else 0
            telemetry["voltage"] = registers[3] / 10.0 if len(registers) > 3 else 0
            telemetry["current"] = registers[4] / 100.0 if len(registers) > 4 else 0
            telemetry["status_code"] = registers[5] if len(registers) > 5 else 0

        return telemetry


class MQTTConnector:
    """
    Connector for MQTT-based IoT devices.

    MQTT is the most popular IoT messaging protocol for
    sensor data collection and actuator control.

    Requirements:
        pip install paho-mqtt

    Physical Setup:
        1. Set up an MQTT broker (e.g., Mosquitto) on the network
        2. Configure IoT devices to publish to the broker
        3. Set broker IP, port, and topics in config
    """

    def __init__(self, broker_host: str = "192.168.1.50",
                 broker_port: int = 1883,
                 username: str = "",
                 password: str = "",
                 topics: Optional[List[str]] = None):
        """
        Initialize MQTT connector.

        Args:
            broker_host: MQTT broker IP address
            broker_port: MQTT broker port
            username: MQTT username (optional)
            password: MQTT password (optional)
            topics: List of topics to subscribe to
        """
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.username = username
        self.password = password
        self.topics = topics or ["scada/sensors/#", "iot/telemetry/#"]
        self.client = None
        self.connected = False
        self.received_messages: List[Dict[str, Any]] = []
        self.latest_data: Dict[str, Any] = {}

    def connect(self) -> bool:
        """Connect to MQTT broker."""
        try:
            import paho.mqtt.client as mqtt

            self.client = mqtt.Client(client_id="self_healing_network")

            if self.username:
                self.client.username_pw_set(self.username, self.password)

            self.client.on_connect = self._on_connect
            self.client.on_message = self._on_message
            self.client.on_disconnect = self._on_disconnect

            self.client.connect(self.broker_host, self.broker_port, 60)
            self.client.loop_start()

            # Wait for connection
            time.sleep(2)
            return self.connected

        except ImportError:
            logger.error(
                "paho-mqtt not installed. Install with: pip install paho-mqtt\n"
                "This is required for connecting to MQTT IoT devices."
            )
            return False
        except Exception as e:
            logger.error(f"MQTT connection error: {e}")
            return False

    def disconnect(self) -> None:
        """Disconnect from MQTT broker."""
        if self.client:
            self.client.loop_stop()
            self.client.disconnect()
            self.connected = False
            logger.info("Disconnected from MQTT broker")

    def _on_connect(self, client, userdata, flags, rc):
        """Callback when connected to broker."""
        if rc == 0:
            self.connected = True
            logger.info(f"Connected to MQTT broker at {self.broker_host}:{self.broker_port}")
            for topic in self.topics:
                client.subscribe(topic)
                logger.info(f"Subscribed to topic: {topic}")
        else:
            logger.error(f"MQTT connection failed with code: {rc}")

    def _on_message(self, client, userdata, msg):
        """Callback when message received."""
        try:
            payload = json.loads(msg.payload.decode())
        except (json.JSONDecodeError, UnicodeDecodeError):
            payload = msg.payload.decode()

        message = {
            "topic": msg.topic,
            "payload": payload,
            "timestamp": time.time(),
        }
        self.received_messages.append(message)
        self.latest_data[msg.topic] = payload

    def _on_disconnect(self, client, userdata, rc):
        """Callback on disconnect."""
        self.connected = False
        if rc != 0:
            logger.warning(f"Unexpected MQTT disconnect (rc={rc})")

    def publish(self, topic: str, payload: Any) -> bool:
        """
        Publish a message to an MQTT topic.

        Args:
            topic: MQTT topic
            payload: Message payload (will be JSON-encoded if dict/list)

        Returns:
            True if published successfully
        """
        if not self.connected:
            logger.error("Not connected to MQTT broker")
            return False

        try:
            if isinstance(payload, (dict, list)):
                payload = json.dumps(payload)
            result = self.client.publish(topic, payload)
            return result.rc == 0
        except Exception as e:
            logger.error(f"MQTT publish error: {e}")
            return False

    def get_latest_data(self) -> Dict[str, Any]:
        """Get the latest received data from all topics."""
        return self.latest_data.copy()

    def get_sensor_reading(self, topic: str) -> Optional[Any]:
        """Get the latest reading from a specific sensor topic."""
        return self.latest_data.get(topic)


class OPCUAConnector:
    """
    Connector for OPC UA industrial automation servers.

    OPC UA is the modern standard for industrial communication,
    providing secure, reliable data exchange.

    Requirements:
        pip install opcua

    Physical Setup:
        1. Configure OPC UA server on the industrial system
        2. Set server endpoint URL
        3. Configure security certificates if required
    """

    def __init__(self, endpoint: str = "opc.tcp://192.168.1.100:4840",
                 security_policy: str = "Basic256Sha256"):
        """
        Initialize OPC UA connector.

        Args:
            endpoint: OPC UA server endpoint URL
            security_policy: Security policy to use
        """
        self.endpoint = endpoint
        self.security_policy = security_policy
        self.client = None
        self.connected = False

    def connect(self) -> bool:
        """Connect to OPC UA server."""
        try:
            from opcua import Client

            self.client = Client(self.endpoint)
            self.client.connect()
            self.connected = True
            logger.info(f"Connected to OPC UA server at {self.endpoint}")
            return True

        except ImportError:
            logger.error(
                "opcua not installed. Install with: pip install opcua\n"
                "This is required for connecting to OPC UA servers."
            )
            return False
        except Exception as e:
            logger.error(f"OPC UA connection error: {e}")
            return False

    def disconnect(self) -> None:
        """Disconnect from OPC UA server."""
        if self.client:
            self.client.disconnect()
            self.connected = False
            logger.info("Disconnected from OPC UA server")

    def read_node(self, node_id: str) -> Optional[Any]:
        """
        Read a value from an OPC UA node.

        Args:
            node_id: OPC UA node identifier

        Returns:
            Node value or None on error
        """
        if not self.connected:
            logger.error("Not connected to OPC UA server")
            return None

        try:
            node = self.client.get_node(node_id)
            return node.get_value()
        except Exception as e:
            logger.error(f"OPC UA read error for node {node_id}: {e}")
            return None

    def write_node(self, node_id: str, value: Any) -> bool:
        """Write a value to an OPC UA node."""
        if not self.connected:
            return False

        try:
            node = self.client.get_node(node_id)
            node.set_value(value)
            return True
        except Exception as e:
            logger.error(f"OPC UA write error for node {node_id}: {e}")
            return False


class SerialConnector:
    """
    Connector for legacy serial devices (RS-232/RS-485).

    Used for older SCADA devices that communicate over serial ports.

    Requirements:
        pip install pyserial

    Physical Setup:
        1. Connect USB-to-Serial adapter to computer
        2. Connect serial cable to the SCADA device
        3. Configure baud rate, parity, etc. to match device settings
        4. On Linux: device appears as /dev/ttyUSB0 or /dev/ttyACM0
        5. On Windows: device appears as COM3, COM4, etc.
    """

    def __init__(self, port: str = "/dev/ttyUSB0", baudrate: int = 9600,
                 parity: str = "N", stopbits: int = 1, bytesize: int = 8,
                 timeout: float = 2.0):
        """
        Initialize serial connector.

        Args:
            port: Serial port path
            baudrate: Communication speed
            parity: Parity setting (N=None, E=Even, O=Odd)
            stopbits: Number of stop bits
            bytesize: Number of data bits
            timeout: Read timeout in seconds
        """
        self.port = port
        self.baudrate = baudrate
        self.parity = parity
        self.stopbits = stopbits
        self.bytesize = bytesize
        self.timeout = timeout
        self.serial_conn = None
        self.connected = False

    def connect(self) -> bool:
        """Connect to serial device."""
        try:
            import serial

            self.serial_conn = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                parity=self.parity,
                stopbits=self.stopbits,
                bytesize=self.bytesize,
                timeout=self.timeout,
            )
            self.connected = self.serial_conn.is_open
            if self.connected:
                logger.info(f"Connected to serial device on {self.port}")
            return self.connected

        except ImportError:
            logger.error(
                "pyserial not installed. Install with: pip install pyserial\n"
                "This is required for connecting to serial SCADA devices."
            )
            return False
        except Exception as e:
            logger.error(f"Serial connection error: {e}")
            return False

    def disconnect(self) -> None:
        """Disconnect from serial device."""
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()
            self.connected = False
            logger.info("Disconnected from serial device")

    def send(self, data: bytes) -> bool:
        """Send data to serial device."""
        if not self.connected:
            return False
        try:
            self.serial_conn.write(data)
            return True
        except Exception as e:
            logger.error(f"Serial send error: {e}")
            return False

    def receive(self, size: int = 1024) -> Optional[bytes]:
        """Receive data from serial device."""
        if not self.connected:
            return None
        try:
            return self.serial_conn.read(size)
        except Exception as e:
            logger.error(f"Serial receive error: {e}")
            return None


class PhysicalDeviceConnector:
    """
    Unified connector that manages all physical device connections.

    This class provides a single interface to connect to multiple
    types of physical devices in a SCADA/IoT network.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize physical device connector with configuration.

        Args:
            config: Configuration dictionary with physical_devices section
        """
        phys_cfg = config.get("physical_devices", {})

        # Modbus TCP
        modbus_cfg = phys_cfg.get("modbus", {})
        self.modbus = ModbusTCPConnector(
            host=modbus_cfg.get("host", "192.168.1.100"),
            port=modbus_cfg.get("port", 502),
            unit_id=modbus_cfg.get("unit_id", 1),
            timeout=modbus_cfg.get("timeout", 3.0),
        )

        # MQTT
        mqtt_cfg = phys_cfg.get("mqtt", {})
        self.mqtt = MQTTConnector(
            broker_host=mqtt_cfg.get("broker_host", "192.168.1.50"),
            broker_port=mqtt_cfg.get("broker_port", 1883),
            username=mqtt_cfg.get("username", ""),
            password=mqtt_cfg.get("password", ""),
            topics=mqtt_cfg.get("topics", []),
        )

        # OPC UA
        opcua_cfg = phys_cfg.get("opc_ua", {})
        self.opc_ua = OPCUAConnector(
            endpoint=opcua_cfg.get("endpoint", "opc.tcp://192.168.1.100:4840"),
            security_policy=opcua_cfg.get("security_policy", "Basic256Sha256"),
        )

        # Serial
        serial_cfg = phys_cfg.get("serial", {})
        self.serial = SerialConnector(
            port=serial_cfg.get("port", "/dev/ttyUSB0"),
            baudrate=serial_cfg.get("baudrate", 9600),
            parity=serial_cfg.get("parity", "N"),
            stopbits=serial_cfg.get("stopbits", 1),
            bytesize=serial_cfg.get("bytesize", 8),
        )

        logger.info("PhysicalDeviceConnector initialized")

    def connect_all(self) -> Dict[str, bool]:
        """
        Attempt to connect to all configured physical devices.

        Returns:
            Dictionary of connection status for each protocol
        """
        status = {
            "modbus": self.modbus.connect(),
            "mqtt": self.mqtt.connect(),
            "opc_ua": self.opc_ua.connect(),
            "serial": self.serial.connect(),
        }
        logger.info(f"Physical device connection status: {status}")
        return status

    def disconnect_all(self) -> None:
        """Disconnect from all physical devices."""
        self.modbus.disconnect()
        self.mqtt.disconnect()
        self.opc_ua.disconnect()
        self.serial.disconnect()
        logger.info("All physical devices disconnected")

    def collect_telemetry(self) -> Dict[str, Any]:
        """
        Collect telemetry data from all connected physical devices.

        Returns:
            Dictionary of telemetry data organized by protocol
        """
        telemetry = {"timestamp": time.time()}

        if self.modbus.connected:
            telemetry["modbus"] = self.modbus.get_device_telemetry()

        if self.mqtt.connected:
            telemetry["mqtt"] = self.mqtt.get_latest_data()

        return telemetry
