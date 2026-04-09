# 🛡️ Self-Healing Network for SCADA and IoT

> **AI-Based Fault Prediction & Autonomous Recovery System**  
> ML + Deep Learning + Reinforcement Learning + Real-Time Dashboard

---

## 🚀 Quick Start (3 Commands)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (data generation → training → simulation → dashboard)
python main.py --mode full

# 3. Open dashboard in browser
# → http://localhost:8050
```

Or use the one-click Windows batch file:
```
Double-click run.bat
```

---

## 📋 All Run Modes

| Command | What it does |
|---------|-------------|
| `python main.py --mode full` | Complete pipeline + live dashboard |
| `python main.py --mode generate_data` | Generate synthetic training dataset only |
| `python main.py --mode train` | Train all ML models only |
| `python main.py --mode simulate` | Run simulation only |
| `python main.py --mode dashboard` | Launch dashboard (loads saved data) |
| `python main.py --mode hardware` | Connect real ESP32 hardware via MQTT |
| `python main.py --mode simulate --steps 200` | Run 200 simulation steps |

--- 

## 🏗️ Project Structure

```
self-healing-scada-iot/
│
├── main.py                          # Main orchestrator (entry point)
├── requirements.txt
├── configs/
│   └── config.yaml                  # All configuration parameters
│
├── src/
│   ├── models/
│   │   ├── anomaly_detector.py      # RF + IF + GB + SVM (ML models)
│   │   ├── deep_learning_models.py  # LSTM + Autoencoder (DL models)
│   │   └── rl_agent.py              # DQN Agent (Reinforcement Learning)
│   │
│   ├── healing_engine/
│   │   └── self_healer.py           # Core self-healing orchestrator
│   │
│   ├── simulator/
│   │   └── scada_network.py         # SCADA/IoT network simulator
│   │
│   ├── data_generator/
│   │   └── dataset_generator.py     # Synthetic dataset generation
│   │
│   ├── hardware/
│   │   └── esp32_connector.py       # ESP32 MQTT bridge
│   │
│   └── dashboard/
│       └── app.py                   # Live Dash web dashboard
│
├── arduino/
│   └── esp32_sensor_node/
│       └── esp32_sensor_node.ino    # ESP32 Arduino firmware
│
├── configs/config.yaml
├── data/                            # Generated datasets + logs
├── trained_models/                  # Saved ML/DL model files
├── logs/                            # Application logs
└── HARDWARE_GUIDE.md                # ESP32 wiring + setup guide
```

---

## 🤖 AI/ML Architecture

| Model | Type | Task |
|-------|------|------|
| Random Forest | Supervised | Multi-class fault classification |
| Isolation Forest | Unsupervised | Anomaly detection |
| Gradient Boosting | Supervised | High-accuracy fault classification |
| SVM | Supervised | Fault boundary classification |
| LSTM | Deep Learning | Time-series fault prediction |
| Autoencoder | Deep Learning | Unsupervised anomaly detection |
| DQN Agent | Reinforcement Learning | Learn optimal healing actions |

**20 Network Features** per sample: CPU usage, temperature, latency, bandwidth, packet loss, auth failures, sensor readings, and more.

**11 Fault Types**: Normal, Overheating, Link Failure, Packet Loss, Latency Spike, Unauthorized Access, Data Injection, DoS Attack, MITM, Sensor Drift, Firmware Corruption

**6 Healing Actions**: Node Reboot, Reroute Traffic, Load Balance, Isolate Node, Resource Reallocation, Firmware Rollback

---

## 📊 Dashboard Features

The live dashboard at `http://localhost:8050` shows:
- 🌐 **Real-time network topology graph** (nodes colored by status)
- 📊 **Device status pie chart** (online/fault/degraded)
- ⚠️ **Fault distribution bar chart** (fault types count)
- 🤖 **ML model performance** (accuracy, F1, precision per model)
- 📈 **Healing success rate trend** (rolling average)
- ⏱️ **Healing event timeline** (with healing time in ms)
- 🔧 **Healing actions distribution** (which actions used)
- 💻 **Device CPU & temperature** (per device)
- 📋 **Live healing log table** (last 30 events, color-coded)
- 🔌 **ESP32 hardware panel** (when hardware mode active)

Dashboard **auto-refreshes every 2 seconds** with live data.

---

## 🔌 Hardware Integration (ESP32)

See **[HARDWARE_GUIDE.md](HARDWARE_GUIDE.md)** for complete wiring diagrams.

**Quick Summary:**
1. Wire ESP32 + DHT11 + MQ-2 + Relay + Buzzer per the guide
2. Install `mosquitto` MQTT broker on your PC
3. Edit `arduino/esp32_sensor_node.ino` — set WiFi and broker IP  
4. Upload firmware to ESP32
5. Enable hardware in `configs/config.yaml`: `hardware.enabled: true`
6. Run: `python main.py --mode hardware`

---

## 🛠️ Configuration

Edit `configs/config.yaml` to tune:
- Network topology and device counts
- Dataset size (normal/fault samples)
- ML model hyperparameters
- RL training episodes
- Dashboard refresh rate
- Hardware MQTT broker settings

---

## 📦 Dependencies

```
numpy, pandas, scikit-learn, torch, dash, plotly, pyyaml, paho-mqtt, pyserial
```

Install all: `pip install -r requirements.txt`

> **Note**: PyTorch GPU acceleration is automatically used if CUDA is available.

---

## 🎓 Research Paper Alignment

This project implements concepts from:
*"Self-Healing Networks with AI-Based Fault Prediction in IoT Ecosystems"*

Key contributions:
- Multi-model ensemble for robust fault detection
- DQN-based adaptive healing strategy learning
- Knowledge-base for iterative improvement
- Proactive + reactive healing dual strategy
