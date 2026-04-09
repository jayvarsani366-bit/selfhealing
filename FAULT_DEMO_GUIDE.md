# 🎯 Presentation Demonstration Guide (Live Fault Injection)

This guide explains how to use your physical hardware (ESP32 + Sensors) to manually intentionally trigger AI fault warnings and automated healing actions during your live college presentation. The dashboard will automatically reflect these actions.

If you are using **Software Simulation (Dashboard Mode)**, the AI will auto-generate these hardware-specific faults at a realistic rate of approximately **1 fault per minute**.

---

## 🌡️ Fault 1: Device Overheating
**How it works:** The AI detects an abnormally high temperature from the environment.

* **Sensor Used:** DHT11 Temperature Sensor
* **AI Diagnosis:** `DEVICE_OVERHEATING`
* **Healing Action:** Node Reboot/Cycle
* **How to trigger live:**
  1. Turn on a hair dryer (low heat) and aim it at the blue DHT11 sensor from a safe distance (1 foot away).
  2. Alternatively, place a warm cup of coffee near the sensor.
  3. **Result:** Dashboard will flash a red `Device Overheating` alert. You will hear the buzzer beep and the relay click as the AI "reboots" the overheated node.

---

## 💨 Fault 2: Data Injection (Environmental Threat)
**How it works:** The AI detects unexpected gas, smoke, or physical tampering in the environment.

* **Sensor Used:** MQ-2 Gas/Smoke Sensor
* **AI Diagnosis:** `DATA_INJECTION`
* **Healing Action:** Isolate Node (Shut down)
* **How to trigger live:** 
  1. Take a standard gas lighter (unlit) and press the button slightly to release a small amount of gas near the MQ-2 sensor.
  2. Alternatively, light a matchstick, blow it out, and let the smoke waft over the MQ-2 sensor.
  3. **Result:** The system will instantly detect the anomaly, label it as an environmental data threat, and the dashboard will show a `Data Injection` fault. The relay will immediately shut off power to isolate the compromised zone.

---

## 💧 Fault 3: Sensor Drift
**How it works:** The sensor gives readings that slowly drift out of normal calibration due to moisture or degradation.

* **Sensor Used:** DHT11 Humidity Sensor
* **AI Diagnosis:** `SENSOR_DRIFT`
* **Healing Action:** Resource Reallocation
* **How to trigger live:**
  1. Hold a warm, damp cloth or sponge close to (but not touching) the DHT11 sensor.
  2. Alternatively, breathe heavily directly onto the sensor to temporarily spike the humidity.
  3. **Result:** The dashboard will log a cyan `Sensor Drift` event as the AI detects the sudden moisture anomaly disrupting the baseline readings.

---

## 🔌 Fault 4: Link Failure (Network Disconnect)
**How it works:** A physical network link drops, simulating a cut cable or power loss.

* **Component Used:** ESP32 Microcontroller
* **AI Diagnosis:** `LINK_FAILURE`
* **Healing Action:** Reroute Traffic (Switch to backup path)
* **How to trigger live:**
  1. While the system is running and the dashboard is active, simply **unplug the USB cable** powering the ESP32.
  2. Alternatively, temporarily disable your mobile hotspot/Wi-Fi router.
  3. **Result:** The dashboard topology graph will show the device going offline (red), and the AI will log a `Link Failure` event, automatically attempting to `Reroute Traffic` to maintain network stability.

---

## 📝 Tips for the Presentation
* Keep the **Dashboard** open on a large screen during the demonstration. The dark glassmorphism UI is designed to look highly professional.
* Explain the *cause and effect* clearly: *"As I hold this lighter near the sensor, watch the dashboard. The AI will instantly detect the gas spike and autonomously shut down the power relay to prevent a fire."*
* Let the system run for 1-2 minutes without triggering anything manually first, to show the background "Normal" state and auto-simulation.
