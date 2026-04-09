/*
  Self-Healing SCADA/IoT Network — ESP32 Sensor Node Firmware
  =============================================================
  
  Hardware Required:
    - ESP32 CP2102 30-Pin Development Board
    - DHT11 Sensor (Temperature + Humidity)
    - MQ-2 Sensor (Gas / Smoke / LPG)
    - Relay Module (for actuator control)
    - Buzzer (for local alert)
    - Breadboard + Jumper Wires
  
  Pin Connections:
    DHT11:
      VCC    → 3.3V
      GND    → GND
      DATA   → GPIO 4 (DHT_PIN)
    
    MQ-2:
      VCC    → 5V (use Vin pin on ESP32)
      GND    → GND
      A0     → GPIO 34 (MQ2_PIN, analog)
      D0     → GPIO 35 (MQ2_DIGITAL_PIN, digital threshold)
    
    Relay Module:
      VCC    → 5V (Vin pin on ESP32)
      GND    → GND  
      IN     → GPIO 26 (RELAY_PIN)
    
    Buzzer:
      +      → GPIO 27 (BUZZER_PIN)
      -      → GND
  
  Dependencies (Arduino Libraries):
    - PubSubClient (MQTT) — install via Arduino Library Manager
    - DHT sensor library by Adafruit
    - ArduinoJson by benoit-blottiere
  
  How to install libraries:
    Arduino IDE → Tools → Manage Libraries → search + install each one
  
  Upload Steps:
    1. Install ESP32 board in Arduino IDE:
       File → Preferences → Add to Additional Boards Manager URLs:
         https://dl.espressif.com/dl/package_esp32_index.json
       Tools → Board → Boards Manager → search "esp32" → Install
    2. Select Board: "ESP32 Dev Module"
    3. Select Port: Your COM port (check Device Manager)
    4. Fill in WiFi credentials and MQTT broker IP below
    5. Upload!
*/

#include <WiFi.h>
#include <PubSubClient.h>
#include <DHT.h>
#include <ArduinoJson.h>

// ─── PIN DEFINITIONS ─────────────────────────────────────────────────────────
#define DHT_PIN          4       // DHT11 data pin
#define DHT_TYPE         DHT11   // DHT11 sensor type
#define MQ2_ANALOG_PIN   34      // MQ-2 analog output (ADC1 channel)
#define MQ2_DIGITAL_PIN  35      // MQ-2 digital output (threshold exceeded)
#define RELAY_PIN        26      // Relay control (HIGH = ON, active HIGH)
#define BUZZER_PIN       27      // Buzzer (HIGH = beep)
#define LED_STATUS       2       // Built-in blue LED (status indicator)

// ─── WiFi CONFIGURATION ──────────────────────────────────────────────────────
// CHANGE THESE to your WiFi network and MQTT broker!
const char* WIFI_SSID     = "YOUR_WIFI_NAME";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

// MQTT broker = the PC running main.py (your laptop IP on same WiFi)
// Find it: open CMD and run "ipconfig" — look for IPv4 Address
const char* MQTT_BROKER = "192.168.1.XXX";  // CHANGE THIS
const int   MQTT_PORT   = 1883;
const char* MQTT_CLIENT_ID = "esp32_scada_node_1";

// MQTT Topics
const char* TOPIC_SENSOR_DATA = "scada/esp32/sensors";
const char* TOPIC_HEAL_CMD    = "scada/commands/heal";
const char* TOPIC_RELAY_CMD   = "scada/commands/relay";

// ─── THRESHOLDS ───────────────────────────────────────────────────────────────
const float TEMP_HIGH_THRESHOLD = 40.0;   // °C — above this = fault
const float HUMID_HIGH_THRESHOLD = 85.0;  // % — above this = fault
const int   GAS_THRESHOLD = 400;          // ADC value (0–4095) — above = danger

// ─── PUBLISH INTERVAL ─────────────────────────────────────────────────────────
const unsigned long PUBLISH_INTERVAL_MS = 2000;  // Send data every 2 seconds

// ─── GLOBALS ─────────────────────────────────────────────────────────────────
DHT dht(DHT_PIN, DHT_TYPE);
WiFiClient wifiClient;
PubSubClient mqttClient(wifiClient);

bool relayState = false;
bool buzzerState = false;
unsigned long lastPublishTime = 0;
int publishCount = 0;

// ─── SETUP ───────────────────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  Serial.println("\n\n🛡️ Self-Healing SCADA IoT Node — ESP32");
  
  // Initialize pins
  pinMode(LED_STATUS, OUTPUT);
  pinMode(RELAY_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(MQ2_DIGITAL_PIN, INPUT);
  digitalWrite(RELAY_PIN, LOW);    // Relay off at startup
  digitalWrite(BUZZER_PIN, LOW);   // Buzzer off at startup
  
  dht.begin();
  Serial.println("✅ DHT11 initialized");
  
  // Connect WiFi
  connectWiFi();
  
  // Setup MQTT
  mqttClient.setServer(MQTT_BROKER, MQTT_PORT);
  mqttClient.setCallback(onMqttMessage);
  mqttClient.setBufferSize(512);
  
  connectMQTT();
  
  beep(100);  // Single short beep = startup complete
  Serial.println("🚀 Node ready! Publishing to MQTT every 2s");
}

// ─── MAIN LOOP ───────────────────────────────────────────────────────────────
void loop() {
  // Maintain connections
  if (!mqttClient.connected()) {
    connectMQTT();
  }
  mqttClient.loop();
  
  // Publish sensor data on interval
  unsigned long now = millis();
  if (now - lastPublishTime >= PUBLISH_INTERVAL_MS) {
    lastPublishTime = now;
    publishSensorData();
  }
}

// ─── WIFI CONNECTION ─────────────────────────────────────────────────────────
void connectWiFi() {
  Serial.print("🔗 Connecting to WiFi: ");
  Serial.print(WIFI_SSID);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 20) {
    delay(500);
    Serial.print(".");
    attempts++;
    digitalWrite(LED_STATUS, !digitalRead(LED_STATUS));  // blink
  }
  
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println();
    Serial.print("✅ WiFi connected! IP: ");
    Serial.println(WiFi.localIP());
    digitalWrite(LED_STATUS, HIGH);
  } else {
    Serial.println("\n❌ WiFi failed! Check credentials.");
    // Continue offline — will retry in loop
  }
}

// ─── MQTT CONNECTION ─────────────────────────────────────────────────────────
void connectMQTT() {
  if (WiFi.status() != WL_CONNECTED) return;
  
  Serial.print("🔗 Connecting to MQTT: ");
  Serial.print(MQTT_BROKER);
  
  int attempts = 0;
  while (!mqttClient.connected() && attempts < 5) {
    if (mqttClient.connect(MQTT_CLIENT_ID)) {
      Serial.println(" ✅ Connected!");
      mqttClient.subscribe(TOPIC_HEAL_CMD);
      mqttClient.subscribe(TOPIC_RELAY_CMD);
      Serial.print("📥 Subscribed to: ");
      Serial.println(TOPIC_HEAL_CMD);
    } else {
      Serial.print(".");
      delay(2000);
      attempts++;
    }
  }
  
  if (!mqttClient.connected()) {
    Serial.println("\n❌ MQTT failed! Is Mosquitto running on PC?");
    Serial.println("  Run: mosquitto -v");
    Serial.print("  MQTT_BROKER = ");
    Serial.println(MQTT_BROKER);
  }
}

// ─── READ SENSORS ────────────────────────────────────────────────────────────
void publishSensorData() {
  // Read DHT11
  float temperature = dht.readTemperature();
  float humidity = dht.readHumidity();
  
  if (isnan(temperature) || isnan(humidity)) {
    Serial.println("⚠️ DHT11 read failed! Check wiring.");
    temperature = -999;
    humidity = -999;
  }
  
  // Read MQ-2
  int gasLevel = analogRead(MQ2_ANALOG_PIN);
  bool gasDetected = (digitalRead(MQ2_DIGITAL_PIN) == LOW);  // Active LOW
  
  // Auto-alert for local faults (independent of self-healing engine)
  if (temperature > TEMP_HIGH_THRESHOLD && temperature != -999) {
    Serial.println("🌡️ HIGH TEMPERATURE DETECTED!");
    buzzerAlertPattern(3);  // 3 short beeps
  }
  if (gasDetected || gasLevel > GAS_THRESHOLD) {
    Serial.println("💨 GAS/SMOKE DETECTED!");
    buzzerAlertPattern(5);  // 5 rapid beeps
  }
  
  // Build JSON payload
  StaticJsonDocument<256> doc;
  doc["device_id"]   = MQTT_CLIENT_ID;
  doc["temperature"] = temperature;
  doc["humidity"]    = humidity;
  doc["gas_level"]   = gasLevel;
  doc["gas_detected"] = gasDetected;
  doc["relay_state"]  = relayState;
  doc["buzzer_state"] = buzzerState;
  doc["wifi_rssi"]    = WiFi.RSSI();
  doc["uptime_ms"]    = millis();
  doc["publish_count"] = publishCount++;
  
  char jsonBuffer[256];
  serializeJson(doc, jsonBuffer);
  
  // Publish
  if (mqttClient.publish(TOPIC_SENSOR_DATA, jsonBuffer)) {
    Serial.printf("[%lu] 📤 T=%.1f°C H=%.1f%% Gas=%d\n",
                  millis(), temperature, humidity, gasLevel);
  } else {
    Serial.println("❌ Publish failed! Reconnecting...");
    connectMQTT();
  }
  
  // Blink LED to show activity
  blinkLED(1, 50);
}

// ─── MQTT MESSAGE HANDLER ─────────────────────────────────────────────────────
void onMqttMessage(char* topic, byte* payload, unsigned int length) {
  String message = "";
  for (unsigned int i = 0; i < length; i++) {
    message += (char)payload[i];
  }
  
  Serial.print("📥 Command received on [");
  Serial.print(topic);
  Serial.print("]: ");
  Serial.println(message);
  
  // Parse JSON command
  StaticJsonDocument<256> cmd;
  if (deserializeJson(cmd, message) != DeserializationError::Ok) {
    Serial.println("⚠️ Invalid JSON command");
    return;
  }
  
  String action = cmd["action"].as<String>();
  String relayCmd = cmd["relay"].as<String>();
  
  // ── Execute healing action ─────────────────────────────────────────────────
  if (relayCmd == "on" || action == "reroute_traffic" || action == "resource_reallocation") {
    setRelay(true);
    Serial.println("✅ HEAL: Relay ON (reconnecting device)");
  }
  else if (relayCmd == "off" || action == "isolate_node") {
    setRelay(false);
    Serial.println("✅ HEAL: Relay OFF (device isolated)");
  }
  else if (relayCmd == "cycle" || action == "node_reboot" || action == "firmware_rollback") {
    // Power cycle: off 2s, then on
    Serial.println("✅ HEAL: Power cycling device...");
    setRelay(false);
    beep(200);
    delay(2000);
    setRelay(true);
    beep(100);
    Serial.println("✅ HEAL: Device rebooted via relay cycle");
  }
  else if (action == "load_balance") {
    setRelay(true);
    Serial.println("✅ HEAL: Load balance — relay stabilized");
  }
  
  // Buzzer alert for all healing actions
  if (cmd["buzzer"].as<bool>()) {
    buzzerAlertPattern(2);
  }
}

// ─── HARDWARE HELPERS ─────────────────────────────────────────────────────────
void setRelay(bool state) {
  relayState = state;
  digitalWrite(RELAY_PIN, state ? HIGH : LOW);
}

void beep(int durationMs) {
  buzzerState = true;
  digitalWrite(BUZZER_PIN, HIGH);
  delay(durationMs);
  digitalWrite(BUZZER_PIN, LOW);
  buzzerState = false;
}

void buzzerAlertPattern(int count) {
  for (int i = 0; i < count; i++) {
    beep(100);
    delay(100);
  }
}

void blinkLED(int times, int delayMs) {
  for (int i = 0; i < times; i++) {
    digitalWrite(LED_STATUS, HIGH);
    delay(delayMs);
    digitalWrite(LED_STATUS, LOW);
    delay(delayMs);
  }
  // Leave LED on to show connection
  if (WiFi.status() == WL_CONNECTED && mqttClient.connected()) {
    digitalWrite(LED_STATUS, HIGH);
  }
}
