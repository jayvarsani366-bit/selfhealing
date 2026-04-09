"""
SCADA/IoT Network Simulator  [FIXED v2]

Fixes applied:
- F3: link latency now uses mean-reverting random walk (no infinite drift)
- F4: duplicate neighbors prevented with set-based check
- E3: isolate_node in heal_device() now clears fault_type
"""

import random
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.utils.logger import setup_logger

logger = setup_logger("scada_simulator")


class DeviceType(Enum):
    PLC = "plc"
    RTU = "rtu"
    HMI = "hmi"
    IOT_SENSOR = "iot_sensor"
    EDGE_NODE = "edge_node"
    SCADA_MASTER = "scada_master"
    GATEWAY = "gateway"


class DeviceStatus(Enum):
    ONLINE = "online"
    OFFLINE = "offline"
    DEGRADED = "degraded"
    FAULT = "fault"
    RECOVERING = "recovering"
    ISOLATED = "isolated"


class Protocol(Enum):
    MODBUS_TCP = "modbus_tcp"
    DNP3 = "dnp3"
    MQTT = "mqtt"
    OPC_UA = "opc_ua"
    COAP = "coap"


class FaultType(Enum):
    NONE = 0
    DEVICE_OVERHEATING = 1
    LINK_FAILURE = 2
    PACKET_LOSS = 3
    LATENCY_SPIKE = 4
    UNAUTHORIZED_ACCESS = 5
    DATA_INJECTION = 6
    DOS_ATTACK = 7
    MAN_IN_THE_MIDDLE = 8
    SENSOR_DRIFT = 9
    FIRMWARE_CORRUPTION = 10


@dataclass
class NetworkLink:
    source_id: str
    target_id: str
    protocol: Protocol
    bandwidth: float = 100.0
    latency: float = 5.0
    base_latency: float = 5.0        # FIX F3: track base for mean-reversion
    packet_loss_rate: float = 0.0
    is_active: bool = True
    utilization: float = 0.0


@dataclass
class DeviceNode:
    device_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    device_type: DeviceType = DeviceType.IOT_SENSOR
    name: str = ""
    ip_address: str = ""
    status: DeviceStatus = DeviceStatus.ONLINE
    protocol: Protocol = Protocol.MODBUS_TCP
    cpu_usage: float = 0.0
    memory_usage: float = 0.0
    temperature: float = 25.0
    uptime: float = 0.0
    fault_type: FaultType = FaultType.NONE
    last_heartbeat: float = 0.0
    sensor_data: Dict[str, float] = field(default_factory=dict)
    neighbors: List[str] = field(default_factory=list)
    rul_score: float = 100.0   # Remaining Useful Life (%)

    def __post_init__(self):
        if not self.name:
            self.name = f"{self.device_type.value}_{self.device_id}"
        if not self.ip_address:
            self.ip_address = f"192.168.1.{random.randint(10, 254)}"


class SCADANetworkSimulator:
    """Simulates a complete SCADA/IoT network environment."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        net_cfg = config.get("network", {})
        self.num_scada_nodes = net_cfg.get("num_scada_nodes", 5)
        self.num_iot_sensors = net_cfg.get("num_iot_sensors", 20)
        self.num_plc_devices = net_cfg.get("num_plc_devices", 8)
        self.num_rtu_devices = net_cfg.get("num_rtu_devices", 4)
        self.num_hmi_stations = net_cfg.get("num_hmi_stations", 2)
        self.num_edge_nodes = net_cfg.get("num_edge_nodes", 3)
        self.num_fog_gateways = net_cfg.get("num_fog_gateways", 2)
        self.topology = net_cfg.get("topology", "mesh")

        self.devices: Dict[str, DeviceNode] = {}
        self.links: List[NetworkLink] = []
        self.network_time: float = 0.0
        self.fault_history: List[Dict[str, Any]] = []

        self._build_network()
        logger.info(
            f"SCADA Network: {len(self.devices)} devices, "
            f"{len(self.links)} links, topology={self.topology}"
        )

    def _build_network(self) -> None:
        for i in range(self.num_scada_nodes):
            d = DeviceNode(device_type=DeviceType.SCADA_MASTER, name=f"SCADA_Master_{i+1}",
                           ip_address=f"10.0.0.{i+1}", protocol=Protocol.MODBUS_TCP)
            self.devices[d.device_id] = d

        for i in range(self.num_plc_devices):
            d = DeviceNode(device_type=DeviceType.PLC, name=f"PLC_{i+1}",
                           ip_address=f"10.0.1.{i+1}", protocol=Protocol.MODBUS_TCP)
            self.devices[d.device_id] = d

        for i in range(self.num_rtu_devices):
            d = DeviceNode(device_type=DeviceType.RTU, name=f"RTU_{i+1}",
                           ip_address=f"10.0.2.{i+1}", protocol=Protocol.DNP3)
            self.devices[d.device_id] = d

        for i in range(self.num_hmi_stations):
            d = DeviceNode(device_type=DeviceType.HMI, name=f"HMI_{i+1}",
                           ip_address=f"10.0.3.{i+1}", protocol=Protocol.OPC_UA)
            self.devices[d.device_id] = d

        sensor_types = ["temperature", "pressure", "flow", "vibration", "humidity", "voltage", "current"]
        for i in range(self.num_iot_sensors):
            st = sensor_types[i % len(sensor_types)]
            d = DeviceNode(device_type=DeviceType.IOT_SENSOR, name=f"IoT_{st}_{i+1}",
                           ip_address=f"10.0.4.{i+1}", protocol=Protocol.MQTT,
                           sensor_data={st: 0.0})
            self.devices[d.device_id] = d

        for i in range(self.num_edge_nodes):
            d = DeviceNode(device_type=DeviceType.EDGE_NODE, name=f"Edge_Node_{i+1}",
                           ip_address=f"10.0.5.{i+1}", protocol=Protocol.OPC_UA)
            self.devices[d.device_id] = d

        for i in range(self.num_fog_gateways):
            gw = DeviceNode(device_type=DeviceType.GATEWAY, name=f"Fog_Gateway_{i+1}",
                            ip_address=f"10.0.0.{200+i}", protocol=Protocol.OPC_UA)
            self.devices[gw.device_id] = gw

        self._create_topology()

    def _create_topology(self) -> None:
        device_ids = list(self.devices.keys())
        if self.topology == "mesh":
            self._create_mesh_topology(device_ids)
        elif self.topology == "star":
            self._create_star_topology(device_ids)
        elif self.topology == "ring":
            self._create_ring_topology(device_ids)
        else:
            self._create_hybrid_topology(device_ids)

    def _add_link(self, dev_id: str, target_id: str) -> None:
        """Helper to add link avoiding duplicates."""
        existing = any(
            (l.source_id == dev_id and l.target_id == target_id) or
            (l.source_id == target_id and l.target_id == dev_id)
            for l in self.links
        )
        if not existing:
            base_latency = random.uniform(1, 50)
            link = NetworkLink(
                source_id=dev_id,
                target_id=target_id,
                protocol=self.devices[dev_id].protocol,
                bandwidth=random.uniform(10, 1000),
                latency=base_latency,
                base_latency=base_latency,
            )
            self.links.append(link)
            # FIX F4: use set check to prevent duplicate neighbors
            if target_id not in self.devices[dev_id].neighbors:
                self.devices[dev_id].neighbors.append(target_id)
            if dev_id not in self.devices[target_id].neighbors:
                self.devices[target_id].neighbors.append(dev_id)

    def _create_mesh_topology(self, device_ids: List[str]) -> None:
        for dev_id in device_ids:
            num_conn = random.randint(2, min(5, len(device_ids) - 1))
            possible = [d for d in device_ids if d != dev_id]
            targets = random.sample(possible, min(num_conn, len(possible)))
            for target_id in targets:
                self._add_link(dev_id, target_id)

    def _create_star_topology(self, device_ids: List[str]) -> None:
        gateway_id = next(
            (d_id for d_id, d in self.devices.items() if d.device_type == DeviceType.GATEWAY),
            device_ids[0]
        )
        for dev_id in device_ids:
            if dev_id != gateway_id:
                self._add_link(gateway_id, dev_id)

    def _create_ring_topology(self, device_ids: List[str]) -> None:
        for i in range(len(device_ids)):
            next_idx = (i + 1) % len(device_ids)
            self._add_link(device_ids[i], device_ids[next_idx])

    def _create_hybrid_topology(self, device_ids: List[str]) -> None:
        core = [d_id for d_id, d in self.devices.items()
                if d.device_type in (DeviceType.SCADA_MASTER, DeviceType.GATEWAY, DeviceType.HMI)]
        self._create_star_topology(core)
        peripheral = [d_id for d_id in device_ids if d_id not in core]
        self._create_mesh_topology(peripheral)
        for p_id in peripheral:
            core_id = random.choice(core)
            self._add_link(core_id, p_id)

    def simulate_step(self, inject_fault: Optional[FaultType] = None,
                      target_device_id: Optional[str] = None) -> Dict[str, Any]:
        self.network_time += 1.0

        for dev_id, device in self.devices.items():
            if device.status != DeviceStatus.ISOLATED:
                self._update_device_state(device)

        for link in self.links:
            self._update_link_state(link)

        if inject_fault and inject_fault != FaultType.NONE:
            if target_device_id and target_device_id in self.devices:
                target = self.devices[target_device_id]
            else:
                active = [d for d in self.devices.values() if d.status == DeviceStatus.ONLINE]
                target = random.choice(active) if active else None
            if target:
                self._inject_fault(target, inject_fault)

        return self.get_network_state()

    def _update_device_state(self, device: DeviceNode) -> None:
        device.uptime += 1.0
        device.last_heartbeat = self.network_time
        base_cpu = {"plc": 30, "rtu": 25, "hmi": 40, "iot_sensor": 10,
                    "edge_node": 50, "scada_master": 45, "gateway": 35}
        base = base_cpu.get(device.device_type.value, 20)
        device.cpu_usage = min(100, max(0, base + random.gauss(0, 5)))
        device.memory_usage = min(100, max(0, base * 0.8 + random.gauss(0, 3)))
        device.temperature = 25 + device.cpu_usage * 0.3 + random.gauss(0, 1)

        # Advanced: Degrade Remaining Useful Life (RUL)
        degradation = 0.005
        if device.temperature > 50:
            degradation += 0.05
        if device.cpu_usage > 90:
            degradation += 0.02
        if device.fault_type != FaultType.NONE:
            degradation += 0.1
            
        device.rul_score = max(0.0, device.rul_score - degradation)

        if device.device_type == DeviceType.IOT_SENSOR:
            for key in device.sensor_data:
                if key == "temperature":
                    device.sensor_data[key] = 20 + random.gauss(0, 2)
                elif key == "pressure":
                    device.sensor_data[key] = 1013 + random.gauss(0, 5)
                elif key == "flow":
                    device.sensor_data[key] = 50 + random.gauss(0, 3)
                elif key == "vibration":
                    device.sensor_data[key] = 0.5 + abs(random.gauss(0, 0.1))
                elif key == "humidity":
                    device.sensor_data[key] = 60 + random.gauss(0, 5)
                elif key == "voltage":
                    device.sensor_data[key] = 220 + random.gauss(0, 2)
                elif key == "current":
                    device.sensor_data[key] = 5 + abs(random.gauss(0, 0.5))

    def _update_link_state(self, link: NetworkLink) -> None:
        if link.is_active:
            link.utilization = min(1.0, max(0.0, random.uniform(0.1, 0.6)))
            # FIX F3: Mean-reverting random walk — latency trends back to base
            noise = random.gauss(0, 0.3)
            reversion = (link.base_latency - link.latency) * 0.1  # pull toward base
            link.latency = max(0.5, link.latency + noise + reversion)
            link.packet_loss_rate = max(0.0, min(0.05, random.gauss(0.001, 0.002)))

    def _inject_fault(self, device: DeviceNode, fault_type: FaultType) -> None:
        device.fault_type = fault_type
        device.status = DeviceStatus.FAULT

        if fault_type == FaultType.DEVICE_OVERHEATING:
            device.temperature = random.uniform(80, 120)
            device.cpu_usage = random.uniform(90, 100)
        elif fault_type == FaultType.LINK_FAILURE:
            for link in self.links:
                if link.source_id == device.device_id or link.target_id == device.device_id:
                    link.is_active = False
                    break
        elif fault_type == FaultType.PACKET_LOSS:
            for link in self.links:
                if link.source_id == device.device_id or link.target_id == device.device_id:
                    link.packet_loss_rate = random.uniform(0.3, 0.8)
        elif fault_type == FaultType.LATENCY_SPIKE:
            for link in self.links:
                if link.source_id == device.device_id or link.target_id == device.device_id:
                    link.latency = random.uniform(500, 5000)
        elif fault_type == FaultType.UNAUTHORIZED_ACCESS:
            device.cpu_usage = random.uniform(70, 95)
            device.memory_usage = random.uniform(80, 100)
        elif fault_type == FaultType.DATA_INJECTION:
            if device.device_type == DeviceType.IOT_SENSOR:
                for key in device.sensor_data:
                    device.sensor_data[key] *= random.uniform(5, 20)
        elif fault_type == FaultType.DOS_ATTACK:
            device.cpu_usage = random.uniform(95, 100)
            device.memory_usage = random.uniform(90, 100)
            for link in self.links:
                if link.source_id == device.device_id or link.target_id == device.device_id:
                    link.utilization = random.uniform(0.95, 1.0)
        elif fault_type == FaultType.MAN_IN_THE_MIDDLE:
            for link in self.links:
                if link.source_id == device.device_id or link.target_id == device.device_id:
                    link.latency *= random.uniform(2, 5)
        elif fault_type == FaultType.SENSOR_DRIFT:
            if device.device_type == DeviceType.IOT_SENSOR:
                for key in device.sensor_data:
                    device.sensor_data[key] += random.uniform(10, 50)
        elif fault_type == FaultType.FIRMWARE_CORRUPTION:
            device.status = DeviceStatus.DEGRADED
            device.cpu_usage = random.uniform(60, 80)

        self.fault_history.append({
            "timestamp": self.network_time,
            "device_id": device.device_id,
            "device_name": device.name,
            "fault_type": fault_type.name,
            "fault_value": fault_type.value,
        })
        logger.warning(f"Fault injected: {fault_type.name} on {device.name}")

    def get_network_state(self) -> Dict[str, Any]:
        device_states = {}
        for dev_id, device in self.devices.items():
            device_states[dev_id] = {
                "device_id": dev_id,
                "name": device.name,
                "type": device.device_type.value,
                "status": device.status.value,
                "protocol": device.protocol.value,
                "ip_address": device.ip_address,
                "cpu_usage": device.cpu_usage,
                "memory_usage": device.memory_usage,
                "temperature": device.temperature,
                "uptime": device.uptime,
                "rul_score": device.rul_score,
                "fault_type": device.fault_type.value,
                "sensor_data": device.sensor_data,
                "num_neighbors": len(device.neighbors),
            }

        link_states = [{
            "source": l.source_id,
            "target": l.target_id,
            "protocol": l.protocol.value,
            "bandwidth": l.bandwidth,
            "latency": l.latency,
            "packet_loss_rate": l.packet_loss_rate,
            "is_active": l.is_active,
            "utilization": l.utilization,
        } for l in self.links]

        return {
            "timestamp": self.network_time,
            "num_devices": len(self.devices),
            "num_links": len(self.links),
            "devices": device_states,
            "links": link_states,
            "active_faults": sum(1 for d in self.devices.values() if d.fault_type != FaultType.NONE),
        }

    def heal_device(self, device_id: str, action: str) -> bool:
        if device_id not in self.devices:
            logger.error(f"Device {device_id} not found")
            return False

        device = self.devices[device_id]

        if action == "node_reboot":
            device.status = DeviceStatus.ONLINE
            device.cpu_usage = 5.0
            device.memory_usage = 10.0
            device.temperature = 25.0
            device.fault_type = FaultType.NONE
            device.uptime = 0.0
            # A reboot restores a small amount of RUL
            device.rul_score = min(100.0, device.rul_score + 2.0)

        elif action == "reroute_traffic":
            for link in self.links:
                if link.source_id == device_id or link.target_id == device_id:
                    link.is_active = True
                    link.latency = link.base_latency
                    link.packet_loss_rate = 0.001
            device.fault_type = FaultType.NONE
            device.status = DeviceStatus.ONLINE

        elif action == "load_balance":
            device.cpu_usage = max(10, device.cpu_usage * 0.5)
            device.memory_usage = max(10, device.memory_usage * 0.5)
            for link in self.links:
                if link.source_id == device_id or link.target_id == device_id:
                    link.utilization = min(0.5, link.utilization)
            device.fault_type = FaultType.NONE
            device.status = DeviceStatus.ONLINE

        elif action == "isolate_node":
            device.status = DeviceStatus.ISOLATED
            # FIX E3: clear fault_type so device isn't processed again
            device.fault_type = FaultType.NONE
            for link in self.links:
                if link.source_id == device_id or link.target_id == device_id:
                    link.is_active = False

        elif action == "resource_reallocation":
            device.cpu_usage = max(10, device.cpu_usage * 0.4)
            device.memory_usage = max(10, device.memory_usage * 0.4)
            device.fault_type = FaultType.NONE
            device.status = DeviceStatus.ONLINE

        elif action == "firmware_rollback":
            device.status = DeviceStatus.ONLINE
            device.fault_type = FaultType.NONE
            device.cpu_usage = 15.0
            device.memory_usage = 20.0

        else:
            logger.error(f"Unknown healing action: {action}")
            return False

        logger.info(f"Healing '{action}' applied to {device.name}")
        return True

    def get_device_ids(self) -> List[str]:
        return list(self.devices.keys())

    def get_active_faults(self) -> List[Dict[str, Any]]:
        return [
            {
                "device_id": dev_id,
                "device_name": device.name,
                "fault_type": device.fault_type.name,
                "fault_value": device.fault_type.value,
                "device_status": device.status.value,
            }
            for dev_id, device in self.devices.items()
            if device.fault_type != FaultType.NONE
        ]

    def reset(self) -> None:
        for device in self.devices.values():
            device.status = DeviceStatus.ONLINE
            device.fault_type = FaultType.NONE
            device.cpu_usage = random.uniform(10, 30)
            device.memory_usage = random.uniform(10, 30)
            device.temperature = random.uniform(22, 28)
        for link in self.links:
            link.is_active = True
            link.latency = link.base_latency
            link.packet_loss_rate = random.uniform(0, 0.01)
            link.utilization = random.uniform(0.1, 0.4)
        self.network_time = 0.0
        logger.info("Network reset to normal state")
