"""Make the reBotArm SDK talk to the MCU UART bridge.

The B601-DM on this desk enumerates as an Espressif USB-JTAG CDC device
(``/dev/ttyACM0``) and speaks the ``mcu-serial`` protocol.  The upstream
SDK chooses ``Controller.from_dm_serial`` for every ``/dev/tty*`` channel,
which times out on this adapter.  When ``REBOT_ARM_MCU_SERIAL=1`` this
module redirects the SDK's DM-serial constructor to the MCU-serial one.

It is loaded automatically through ``PYTHONPATH`` (see
``scripts/start_arm.sh``) and is inert unless the environment variable is
set, so it cannot affect the vision pipeline or other ROS nodes.
"""
import os

if os.environ.get("REBOT_ARM_MCU_SERIAL") == "1":
    try:
        from motorbridge import Controller

        if not getattr(Controller, "_rebot_mcu_serial_patch", False):
            def _from_dm_serial(cls, serial_port="/dev/ttyACM0", baud=921600):
                return cls.from_mcu_serial(serial_port, baud)

            Controller.from_dm_serial = classmethod(_from_dm_serial)
            Controller._rebot_mcu_serial_patch = True
    except Exception:
        # Never break unrelated Python processes if motorbridge is absent.
        pass