import streamlit as st
import paho.mqtt.client as mqtt
import json
import time

# --- CONFIGURATION ---
MQTT_BROKER = "broker.hivemq.com"
MQTT_TOPIC = "mytraffic/live_counts"
MQTT_PORT = 1883

# Setup Page
st.set_page_config(page_title="Traffic Monitor", layout="wide")
st.title("🚦 Live AI Traffic Dashboard")

# Initialize Session State
if 'counts' not in st.session_state:
    st.session_state['counts'] = {}

# MQTT Callback
def on_message(client, userdata, message):
    try:
        new_data = json.loads(message.payload.decode())
        st.session_state['counts'] = new_data
    except:
        pass

# MQTT Setup
client = mqtt.Client()
client.on_message = on_message
client.connect(MQTT_BROKER, MQTT_PORT, 60)
client.subscribe(MQTT_TOPIC)
client.loop_start()

# --- LIVE UI LAYOUT ---
placeholder = st.empty()

while True:
    with placeholder.container():
        data = st.session_state['counts']
        
        if not data:
            st.warning("Waiting for data from Traffic Counter...")
        else:
            # Create a responsive grid of metrics
            # We sort keys alphabetically for consistent display
            keys = sorted(data.keys())
            
            # Create rows of 4 columns
            cols = st.columns(4)
            for index, key in enumerate(keys):
                col_index = index % 4
                with cols[col_index]:
                    # Display metric with a nice card look
                    st.metric(
                        label=key.upper(), 
                        value=data[key], 
                        delta=None
                    )
                    
            # Total Count
            st.divider()
            total_vehicles = sum(data.values())
            st.metric(label="TOTAL TRAFFIC", value=total_vehicles)

    time.sleep(0.5)