"""Controlador serial para motor DC vía Arduino / L298N."""

import glob
import platform
import time

from app.bootstrap import SERIAL_IMPORT_ERROR, serial


class ArduinoMotorController:
    """Encapsula detección de puertos y comunicación serial con Arduino."""

    def __init__(self, baudrate=115200, timeout=0.05):
        self.baudrate = baudrate
        self.timeout = timeout
        self.serial_port = None
        self.motor_speed = 90
        self.motor_running = False
        self.motor_direction = "FORWARD"

    @staticmethod
    def is_serial_available():
        return serial is not None

    @staticmethod
    def get_import_error():
        return SERIAL_IMPORT_ERROR

    @staticmethod
    def list_ports():
        """Devuelve lista de puertos seriales disponibles según plataforma."""
        if serial is None:
            return []
        if platform.system() == "Windows":
            try:
                from serial.tools import list_ports
                return [p.device for p in list_ports.comports()]
            except Exception:
                return []
        return sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))

    def is_connected(self):
        return self.serial_port is not None and self.serial_port.is_open

    def connect(self, port_name):
        self.serial_port = serial.Serial(port_name, self.baudrate, timeout=self.timeout)
        time.sleep(2.0)
        self.serial_port.reset_input_buffer()

    def disconnect(self):
        if self.serial_port is not None:
            try:
                if self.serial_port.is_open:
                    self.send_command("STOP", quiet=True)
                    self.serial_port.close()
            except Exception:
                pass
            self.serial_port = None
        self.motor_running = False

    def send_command(self, cmd, quiet=False):
        if not self.is_connected():
            return False
        self.serial_port.write((cmd.strip() + "\n").encode("utf-8"))
        self.serial_port.flush()
        if not quiet:
            print(f"[Motor ->] {cmd.strip()}")
        return True

    def read_lines(self):
        if not self.is_connected():
            return []
        lines = []
        while self.serial_port.in_waiting > 0:
            line = self.serial_port.readline().decode("utf-8", errors="ignore").strip()
            if line:
                lines.append(line)
        return lines
