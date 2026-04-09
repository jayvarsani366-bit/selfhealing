"""
Self-Healing Network for SCADA and IoT  [FIXED + ENHANCED v2]
=============================================================

Main Orchestrator — complete end-to-end pipeline.

Fixes applied:
- H2: dashboard mode reloads trained models correctly
- H3: file existence checks before training
- Added: hardware mode, live dashboard data push, simulation loop integration

Usage:
    python main.py --mode full          # Full pipeline
    python main.py --mode generate_data # Dataset only
    python main.py --mode train         # Train models only
    python main.py --mode simulate      # Simulate
    python main.py --mode dashboard      # Dashboard only
    python main.py --mode hardware       # Real ESP32 hardware mode
"""

import argparse
import json
import os
import sys
import threading
import time
import warnings
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.data_generator.dataset_generator import DatasetGenerator
from src.healing_engine.self_healer import SelfHealingEngine
from src.models.anomaly_detector import AnomalyDetector
from src.models.deep_learning_models import AutoencoderTrainer, LSTMTrainer
from src.models.rl_agent import DQNAgent, HealingEnvironment
from src.simulator.scada_network import FaultType, SCADANetworkSimulator
from src.utils.helpers import load_config, save_json
from src.utils.logger import setup_logger

logger = setup_logger("main")


def generate_data(config: Dict[str, Any]) -> None:
    logger.info("=" * 60)
    logger.info("STEP 1: Generating Synthetic Datasets")
    logger.info("=" * 60)

    os.makedirs("data", exist_ok=True)
    generator = DatasetGenerator(config)
    train_df, test_df = generator.generate_dataset(save_path="data")
    logger.info(f"Tabular: {len(train_df)} train, {len(test_df)} test samples")

    lstm_cfg = config.get("models", {}).get("lstm", {})
    seq_length = lstm_cfg.get("sequence_length", 30)
    X_train, y_train, X_test, y_test = generator.generate_time_series_dataset(
        num_sequences=1000, seq_length=seq_length, save_path="data"
    )
    logger.info(f"Time-series: X_train={X_train.shape}, X_test={X_test.shape}")
    logger.info("Dataset generation complete!")


def train_models(config: Dict[str, Any]) -> Dict[str, Any]:
    logger.info("=" * 60)
    logger.info("STEP 2: Training ML/DL Models")
    logger.info("=" * 60)

    # FIX H3: check files exist before loading
    required = ["data/train_dataset.csv", "data/test_dataset.csv"]
    for path in required:
        if not os.path.exists(path):
            logger.error(f"Required file not found: {path}")
            logger.info("Run: python main.py --mode generate_data  first!")
            sys.exit(1)

    all_results = {}
    train_df = pd.read_csv("data/train_dataset.csv")
    test_df = pd.read_csv("data/test_dataset.csv")

    feature_cols = [c for c in train_df.columns if c not in ("fault_label", "is_anomaly")]
    X_train = train_df[feature_cols].values
    y_train = train_df["fault_label"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["fault_label"].values
    logger.info(f"Data loaded: X_train={X_train.shape}, X_test={X_test.shape}")

    # ML Models
    logger.info("\n--- Training ML Models ---")
    detector = AnomalyDetector(config)
    detector.fit(X_train, y_train)
    ml_results = detector.evaluate(X_test, y_test)
    all_results["ml_models"] = ml_results
    os.makedirs("trained_models", exist_ok=True)
    detector.save_models("trained_models")

    logger.info("\nML Results:")
    for name, metrics in ml_results.items():
        logger.info(f"  {name}: accuracy={metrics.get('accuracy', 0):.4f}  f1={metrics.get('f1_score', 0):.4f}")

    # LSTM
    logger.info("\n--- Training LSTM ---")
    try:
        if os.path.exists("data/X_train_ts.npy"):
            X_train_ts = np.load("data/X_train_ts.npy")
            y_train_ts = np.load("data/y_train_ts.npy")
            X_test_ts = np.load("data/X_test_ts.npy")
            y_test_ts = np.load("data/y_test_ts.npy")

            trainer = LSTMTrainer(config)
            trainer.build_model(input_size=X_train_ts.shape[2])
            val_split = int(len(X_train_ts) * 0.9)
            trainer.train(X_train_ts[:val_split], y_train_ts[:val_split],
                          X_train_ts[val_split:], y_train_ts[val_split:])
            lstm_res = trainer.evaluate(X_test_ts, y_test_ts)
            all_results["lstm"] = lstm_res
            trainer.save_model("trained_models/lstm_model.pth")
            logger.info(f"  LSTM: accuracy={lstm_res['accuracy']:.4f}  f1={lstm_res.get('f1_score', 0):.4f}")
        else:
            logger.warning("Time-series data not found. Skipping LSTM training.")
    except Exception as e:
        logger.error(f"LSTM training failed: {e}")
        all_results["lstm"] = {"error": str(e)}

    # Autoencoder
    logger.info("\n--- Training Autoencoder ---")
    try:
        normal_mask = y_train == 0
        ae_trainer = AutoencoderTrainer(config)
        ae_trainer.build_model(input_dim=X_train.shape[1])
        ae_trainer.train(X_train[normal_mask])
        ae_res = ae_trainer.evaluate(X_test, y_test)
        all_results["autoencoder"] = ae_res
        ae_trainer.save_model("trained_models/autoencoder_model.pth")
        logger.info(f"  Autoencoder: accuracy={ae_res['accuracy']:.4f}  f1={ae_res.get('f1_score', 0):.4f}")
    except Exception as e:
        logger.error(f"Autoencoder training failed: {e}")
        all_results["autoencoder"] = {"error": str(e)}

    # DQN
    logger.info("\n--- Training DQN Agent ---")
    try:
        rl_agent = DQNAgent(config)
        env = HealingEnvironment(state_size=config.get("reinforcement_learning", {}).get("state_size", 20))
        rl_history = rl_agent.train(env)
        final_reward = float(np.mean(rl_agent.episode_rewards[-50:]))
        all_results["dqn_agent"] = {"final_avg_reward": final_reward, "total_episodes": len(rl_agent.episode_rewards)}
        rl_agent.save_model("trained_models/dqn_agent.pth")
        logger.info(f"  DQN: final_avg_reward={final_reward:.2f}")
    except Exception as e:
        logger.error(f"DQN training failed: {e}")
        all_results["dqn_agent"] = {"error": str(e)}

    save_json(all_results, "data/training_results.json")
    logger.info("\nAll training done! Results → data/training_results.json")
    return all_results


def _load_models_if_available(config):
    """Helper: load trained ML detector and DQN agent if saved."""
    detector = AnomalyDetector(config)
    try:
        # Avoid noisy warnings when loading pickled sklearn models from other versions.
        # If results look suspicious, prefer re-training with `--mode train`.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Trying to unpickle estimator.*")
            detector.load_models("trained_models")
        logger.info("Loaded pre-trained ML models")
    except Exception:
        logger.warning("No pre-trained ML models found. Using rule-based detection.")
        detector = None

    rl_agent = None
    try:
        rl_agent = DQNAgent(config)
        rl_agent.load_model("trained_models/dqn_agent.pth")
        logger.info("Loaded pre-trained DQN agent")
    except Exception:
        logger.warning("No pre-trained DQN agent found. Using rule-based healing.")

    return detector, rl_agent


def run_simulation(config: Dict[str, Any], num_steps: int = 100,
                   live_dashboard_push: bool = False) -> Dict[str, Any]:
    logger.info("=" * 60)
    logger.info("STEP 3: Running Self-Healing Simulation")
    logger.info("=" * 60)

    network = SCADANetworkSimulator(config)
    detector, rl_agent = _load_models_if_available(config)

    # Use ALL faults round-robin or randomly for diverse demo
    all_faults = [f for f in FaultType if f != FaultType.NONE]
    fault_idx = 0

    healer = SelfHealingEngine(config=config, network=network,
                               anomaly_detector=detector, rl_agent=rl_agent)

    # Load model results for dashboard
    model_results = {}
    if os.path.exists("data/training_results.json"):
        try:
            with open("data/training_results.json") as f:
                model_results = json.load(f)
        except Exception:
            pass

    logger.info(f"\nSimulating {num_steps} time steps (fault injection rate: 20%)")
    for step in range(num_steps):
        inject_fault = None
        # 0.10 probability per 2-second step = ~3 faults per minute
        if np.random.random() < 0.10:
            inject_fault = all_faults[fault_idx % len(all_faults)]
            fault_idx += 1

        # Check autopilot state from dashboard
        try:
            from src.dashboard.app import get_autopilot_state
            autopilot = get_autopilot_state()
        except ImportError:
            autopilot = True

        network_state = network.simulate_step(inject_fault=inject_fault)
        actions = healer.monitor_and_heal(network_state, autopilot_enabled=autopilot)

        # Push live data to dashboard
        if live_dashboard_push:
            try:
                from src.dashboard.app import update_live_data, get_manual_actions
                
                # Check for manual overrides from the dashboard
                manual_actions = get_manual_actions()
                for d_id, act in manual_actions:
                    logger.info(f"Applying MANUAL OVERRIDE: {act} on {d_id}")
                    healer.execute_manual_healing(d_id, act)
                    
                update_live_data(
                    network_state=network_state,
                    healing_log=healer.get_healing_log(),
                    healing_stats=healer.get_statistics(),
                    model_results=model_results,
                )
            except Exception as e:
                pass

        if (step + 1) % 20 == 0:
            stats = healer.get_statistics()
            logger.info(
                f"  Step {step+1}/{num_steps}: "
                f"detected={stats['total_faults_detected']} "
                f"healed={stats['total_faults_healed']} "
                f"rate={stats['healing_success_rate']:.2%}"
            )

        time.sleep(2.0)   # Step matches 2 second dashboard interval

    final_stats = healer.get_statistics()
    healer.save_state("data")

    logger.info("\n" + "=" * 60)
    logger.info("SIMULATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"Total faults detected:  {final_stats['total_faults_detected']}")
    logger.info(f"Total faults healed:    {final_stats['total_faults_healed']}")
    logger.info(f"Healing success rate:   {final_stats['healing_success_rate']:.2%}")
    logger.info(f"Average healing time:   {final_stats['average_healing_time']*1000:.3f} ms")

    return {"statistics": final_stats, "healing_log": healer.get_healing_log(),
            "network_state": network.get_network_state()}


def run_dashboard_mode(config: Dict[str, Any]) -> None:
    logger.info("=" * 60)
    logger.info("STEP 4: Launching Live Monitoring Dashboard")
    logger.info("=" * 60)

    # FIX H2: Load data and models properly
    healing_stats = None
    healing_log = None
    model_results = None
    network_state = None

    try:
        if os.path.exists("data/healing_stats.json"):
            with open("data/healing_stats.json") as f:
                healing_stats = json.load(f)
        if os.path.exists("data/healing_log.json"):
            with open("data/healing_log.json") as f:
                healing_log = json.load(f)
        if os.path.exists("data/training_results.json"):
            with open("data/training_results.json") as f:
                model_results = json.load(f)
        logger.info("Loaded saved simulation data for dashboard")
    except Exception as e:
        logger.info(f"No saved data found ({e}). Starting live simulation in background.")

    # Always run simulation in background thread so dashboard has live continuous data and faults
    logger.info("Running continuous live simulation in background thread...")
    def background_sim():
        run_simulation(config, num_steps=9999999, live_dashboard_push=True)
    t = threading.Thread(target=background_sim, daemon=True)
    t.start()

    from src.dashboard.app import run_dashboard
    dash_cfg = config.get("dashboard", {})
    run_dashboard(
        network_state=network_state,
        healing_stats=healing_stats,
        model_results=model_results,
        healing_log=healing_log,
        host=dash_cfg.get("host", "0.0.0.0"),
        port=dash_cfg.get("port", 8050),
        update_interval=dash_cfg.get("update_interval", 2000),
        debug=False,
    )


def run_hardware_mode(config: Dict[str, Any]) -> None:
    """Run with real ESP32 hardware via MQTT."""
    logger.info("=" * 60)
    logger.info("HARDWARE MODE: Connecting to ESP32 via MQTT")
    logger.info("=" * 60)

    from src.hardware.esp32_connector import ESP32Connector

    connector = ESP32Connector(config)
    if not connector.start():
        logger.error("Failed to connect to MQTT broker.")
        logger.info("Make sure Mosquitto is running: mosquitto -v")
        logger.info("And ESP32 is powered on and connected to WiFi.")
        return

    network = SCADANetworkSimulator(config)
    detector, rl_agent = _load_models_if_available(config)
    healer = SelfHealingEngine(config=config, network=network,
                               anomaly_detector=detector, rl_agent=rl_agent)

    def on_esp32_data(data):
        """Called every time ESP32 sends sensor reading."""
        dev_state = data.to_network_device_state(config)
        if dev_state["fault_type"] > 0:
            logger.warning(f"Hardware fault detected! Type: {dev_state['fault_type']}")
            # Determine action
            features = healer._extract_features(dev_state)
            action = healer._determine_action(features, dev_state["fault_type"], 1.0)
            logger.info(f"Sending healing command: {action}")
            connector.send_heal_command(action)

        # Push to dashboard
        try:
            from src.dashboard.app import update_live_data
            update_live_data(hardware_data=data.to_dict())
        except Exception:
            pass

    connector.on_data_received(on_esp32_data)

    # Run dashboard in background with hardware panel
    logger.info(f"Dashboard: http://localhost:{config.get('dashboard', {}).get('port', 8050)}")
    try:
        def background_dash():
            from src.dashboard.app import run_dashboard
            dash_cfg = config.get("dashboard", {})
            run_dashboard(host=dash_cfg.get("host", "0.0.0.0"),
                          port=dash_cfg.get("port", 8050))
        t = threading.Thread(target=background_dash, daemon=True)
        t.start()

        logger.info("Listening for ESP32 data... Press Ctrl+C to stop.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Stopping hardware mode...")
        connector.stop()


def run_full_pipeline(config: Dict[str, Any]) -> None:
    logger.info("#" * 60)
    logger.info("#  SELF-HEALING NETWORK FOR SCADA & IoT")
    logger.info("#  Complete End-to-End Pipeline")
    logger.info("#" * 60)

    start = time.time()
    generate_data(config)
    model_results = train_models(config)

    # Start dashboard in background, then run simulation with live push
    from src.dashboard.app import run_dashboard

    def sim_then_done():
        time.sleep(3)   # let dashboard start
        run_simulation(config, num_steps=100, live_dashboard_push=True)
        elapsed = time.time() - start
        logger.info(f"\n✅ Full pipeline complete in {elapsed:.1f}s")
        logger.info("Dashboard still running — Ctrl+C to exit.")

    t = threading.Thread(target=sim_then_done, daemon=True)
    t.start()

    dash_cfg = config.get("dashboard", {})
    logger.info(f"\n🚀 Dashboard: http://localhost:{dash_cfg.get('port', 8050)}")
    run_dashboard(
        model_results=model_results,
        host=dash_cfg.get("host", "0.0.0.0"),
        port=dash_cfg.get("port", 8050),
        update_interval=dash_cfg.get("update_interval", 2000),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Self-Healing Network for SCADA and IoT",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode full           # Complete pipeline + live dashboard
  python main.py --mode generate_data  # Generate datasets only
  python main.py --mode train          # Train ML/DL models only
  python main.py --mode simulate       # Simulation only
  python main.py --mode dashboard      # Dashboard only (loads saved data)
  python main.py --mode hardware       # Real ESP32 hardware via MQTT
        """,
    )
    parser.add_argument("--mode", type=str, default="full",
                        choices=["full", "generate_data", "train", "simulate", "dashboard", "hardware"],
                        help="Operation mode (default: full)")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--steps", type=int, default=100, help="Simulation steps")

    args = parser.parse_args()
    config = load_config(args.config)

    if args.mode == "full":
        run_full_pipeline(config)
    elif args.mode == "generate_data":
        generate_data(config)
    elif args.mode == "train":
        train_models(config)
    elif args.mode == "simulate":
        run_simulation(config, num_steps=args.steps, live_dashboard_push=False)
    elif args.mode == "dashboard":
        run_dashboard_mode(config)
    elif args.mode == "hardware":
        run_hardware_mode(config)


if __name__ == "__main__":
    main()
