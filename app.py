import streamlit as st
import pickle
import numpy as np

pipeRanF = pickle.load(open('pipeRanF.pkl','rb'))
df = pickle.load(open('df.pkl', 'rb'))
st.title("Laptop Price Predictor")
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

company = st.selectbox("Brand", df['Manufacturer'].unique())

Type = st.selectbox('Type', df['Category'].unique())
ram = st.selectbox('RAM(in GB)', [2, 4, 6, 8, 12, 16, 24, 32, 64])
weight = st.number_input('Weight of the Laptop')
touchscreen = st.selectbox('Touchscreen', ['No', 'Yes'])
ips = st.selectbox('IPS', ['No', 'Yes'])
screen_size = st.number_input('Screen Size')
resolution = st.selectbox('Screen Resolution', ['1920 x 1080', '1366 x 768', '1600 x 900',
            '3840 x 2160', '3200 x 1800', '2880 x 1800', '2560 x 1600', '2560 x 1400',
            '2304 x 1440' ])
cpu = st.selectbox('CPU Brand', df['CPU Brand'].unique())
cpu_speed = st.number_input('Cpu Speed')
hdd = st.selectbox('HDD(in GB)', [0, 128, 256, 512, 1024, 2048])
ssd = st.selectbox('SSD(in GB)', [0, 8, 128, 256, 512, 1024])
gpu_brand = st.selectbox('Gpu Brand', df['GPU Brand'].unique())
os = st.selectbox('OS', df['OS'].unique())

if st.button("Predict Price"):
    #query
    ppi = 0
    if touchscreen == 'Yes':
        touchscreen = 1
    else:
        touchscreen = 0

    if ips == 'Yes':
        ips = 1
    else:
        ips = 0

    X_res = int(resolution.split('x')[0])
    Y_res = int(resolution.split('x')[1])
    ppi = ((X_res**2) + (Y_res**2))**0.5/screen_size
    query = np.array([company, Type, ram, weight, touchscreen, ips, ppi, cpu, cpu_speed,
                      hdd, ssd, gpu_brand, os])
    query = query.reshape(1, -1)
    st.title("The predicted price of this configuration is " + str(int(np.exp(pipeRanF.predict(query)))))
    # prediction = np.exp(pipeRanF.predict(query)[0])
    #
    # # Display the prediction
    # st.title(f"The predicted price of this configuration is ${int(prediction)}")