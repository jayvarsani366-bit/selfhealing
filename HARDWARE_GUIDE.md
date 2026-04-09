# 🔌 Hardware Setup Guide (ESP32 + Sensors)

This guide explains how to connect and configure the real hardware components for the **Self-Healing SCADA/IoT Network**.

---

## 🛠️ Components List
1. **ESP32 Dev Board** (30-Pin CP2102)
2. **DHT11 Sensor** (Temperature & Humidity)
3. **MQ-2 Sensor** (Gas & Smoke)
4. **Relay Module** (1-Channel or 4-Channel)
5. **Active Buzzer**
6. **Breadboard** & **Jumper Wires** (Male-to-Male, Male-to-Female)

---

## 📐 Wiring Diagram

### 1. DHT11 (Climate Sensor)
| DHT11 Pin | ESP32 Pin | Note |
|-----------|-----------|------|
| VCC       | 3V3       |      |
| GND       | GND       |      |
| DATA      | GPIO 4    |      |

### 2. MQ-2 (Gas/Smoke Sensor)
| MQ-2 Pin | ESP32 Pin | Note |
|----------|-----------|------|
| VCC      | Vin (5V)  | Sensor requires 5V for heater |
| GND      | GND       |      |
| A0 (An)  | GPIO 34   | Analog reading (ADC) |
| D0 (Dig) | GPIO 35   | Digital threshold |

### 3. Relay Module (Healing Actuator)
| Relay Pin | ESP32 Pin | Note |
|-----------|-----------|------|
| VCC       | Vin (5V)  |      |
| GND       | GND       |      |
| IN / SIG  | GPIO 26   | Triggers healing actions |

### 4. Buzzer (Alert)
| Buzzer Pin | ESP32 Pin | Note |
|------------|-----------|------|
| Positive (+) | GPIO 27 |      |
| Negative (-) | GND     |      |

---

## 💻 Software Setup (PC Side)

### 1. Install Mosquitto MQTT Broker
The ESP32 communicates with your PC via MQTT.
- Download: [mosquitto.org/download/](https://mosquitto.org/download/)
- Launch with: `mosquitto -v`

### 2. Find your PC's Local IP
Open Command Prompt and type:
```bash
ipconfig
```
Look for **IPv4 Address** (e.g., `192.168.1.15`). You will need this for the ESP32 code.

---

## 🚀 Uploading Firmware (Arduino IDE)

1. Open `arduino/esp32_sensor_node/esp32_sensor_node.ino` in Arduino IDE.
2. Install **ESP32 Board Support**:
   - `File → Preferences → Additional Boards Manager URLs`
   - Add: `https://dl.espressif.com/dl/package_esp32_index.json`
   - `Tools → Board → Boards Manager → Search "esp32" → Install`
3. Install **Required Libraries**:
   - `PubSubClient` (by Nick O'Leary)
   - `DHT sensor library` (by Adafruit)
   - `ArduinoJson` (by Benoit Blanchon)
4. **Edit the code**:
   - Set `WIFI_SSID` and `WIFI_PASSWORD`.
   - Set `MQTT_BROKER` to your PC's IP address.
5. Select Board **"ESP32 Dev Module"** and your **COM Port**.
6. Click **Upload**!

---

## ✅ Testing the Hardware

1. Start Mosquitto on your PC: `mosquitto -v`.
2. Power on the ESP32.
3. Open the Arduino Serial Monitor (115200 baud).
4. You should see: `✅ WiFi connected!` and `📤 T=28.5°C H=60.0%`.
5. On your PC, run:
   ```bash
   python main.py --mode hardware
   ```
6. Open Dashboard: `http://localhost:8050`. Check the **Hardware Panel** at the bottom.
7. **Test Fault Response**: 
   - Blow smoke near MQ-2 or hold a lighter nearby (don't burn it!).
   - Dashboard will detect the gas, and you will hear the **Buzzer** beep as the **Relay** clicks!
