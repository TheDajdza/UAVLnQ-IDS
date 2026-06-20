import zmq
from pymavlink import mavutil
import struct

def main():
    # Initialize ZMQ Context and SUB Socket
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    
    # Connect to the ns-3 position simulation publisher port
    socket.connect("tcp://localhost:5556")
    
    # Subscribe to all messages (empty string means accept everything)
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    
    print("=========================================================")
    print(" Listening for Drone Telemetry on ZMQ Port 5556...      ")
    print(" Press Ctrl+C to exit.                                   ")
    print("=========================================================\n")

    # Initialize a dummy mavlink connection object purely to use its parsing logic
    # MAVLink 2.0 is highly recommended for modern ArduPilot streams
    mav_parser = mavutil.mavlink_connection('udpout:localhost:0', dialect='ardupilotmega')

    try:
        while True:
            # Receive binary packet
            message_bytes = socket.recv()
            
            if len(message_bytes) < 2:
                continue

            # Unpack the 1-byte Message Type and 1-byte Drone ID
            msg_type, drone_id = struct.unpack("BB", message_bytes[:2])
            raw_mavlink_payload = message_bytes[2:]

            # Pass the remaining bytes into the MAVLink parser stream
            # The ns-3 script forwards the exact byte block matching the message
            for byte in raw_mavlink_payload:
                # mavlink_parse_char returns a decoded object once a full packet frame accumulates
                msg = mav_parser.mav.parse_char(bytes([byte]))
                
                if msg is not None:
                    print(f"[Drone {drone_id}] ", end="")
                    
                    # ---------------------------------------------------------
                    # Parse Message Type 0: GPS Data
                    # ---------------------------------------------------------
                    if msg_type == 0 and msg.get_type() == 'GPS_RAW_INT':
                        lat = msg.lat / 1e7
                        lon = msg.lon / 1e7
                        alt = msg.alt / 1000.0  # mm to meters
                        print(f"📡 GPS POSITION -> Lat: {lat:.6f}°, Lon: {lon:.6f}°, Alt: {alt:.2f}m")
                    
                    # ---------------------------------------------------------
                    # Parse Message Type 1: System Status
                    # ---------------------------------------------------------
                    elif msg_type == 1 and msg.get_type() == 'SYS_STATUS':
                        v_bat = msg.voltage_battery / 1000.0  # mV to Volts
                        bat_rem = msg.battery_remaining
                        drop_rate = msg.drop_rate_comm / 100.0  # Base percentage scaling
                        print(f"🔋 SYS STATUS   -> Battery: {v_bat:.2f}V ({bat_rem}%), Packet Drop Rate: {drop_rate:.2f}%")
                    
                    # ---------------------------------------------------------
                    # Parse Message Type 2: Heartbeat State
                    # ---------------------------------------------------------
                    elif msg_type == 2 and msg.get_type() == 'HEARTBEAT':
                        # Mapping integers to readable strings from pymavlink enumerations
                        flight_mode = mavutil.mode_string_v10(msg)
                        sys_status = msg.system_status
                        print(f"❤️  HEARTBEAT   -> Mode: {flight_mode}, System Status Flag: {sys_status}")
                    
                    else:
                        # Fallback for unexpected mapping mismatches
                        print(f"❓ UNKNOWN MSG  -> Type {msg_type} Raw ID: {msg.get_type()}")

    except KeyboardInterrupt:
        print("\nDisconnecting from ZMQ stream. Exiting cleanly.")
    finally:
        socket.close()
        context.term()

if __name__ == "__main__":
    main()
