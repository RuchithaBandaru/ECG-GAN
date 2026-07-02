from utils.data_util import *
import pickle

if __name__ == '__main__':

    # Modify dataset path if necessary
    AA_DATASET_DIR = 'C:\\Users\\nrban\\OneDrive\\Desktop\\ECG-GAN\\mit-bih-arrhythmia-database-1.0.0'   # MIT-BIH Arrhythmia Database
    AF_DATASET_DIR = 'C:\\Users\\nrban\\OneDrive\\Desktop\\ECG-GAN\\training2017'   # AF Classification dataset
    LABEL_PATH = 'C:\\Users\\nrban\\OneDrive\\Desktop\\ECG-GAN\\training2017\\REFERENCE-original.csv'


    dataloader = DataLoader()
    print("Loading Data ...")
    ECG_AF = dataloader.load_af_challenge_db(AF_DATASET_DIR, LABEL_PATH, save=True)
    print("Processing ECG signal...")
    print("Processing AF dataset...")
    AF_hrbt = dataloader.process_signals(signals=ECG_AF, sampling_rate=300, save=True, save_name='AF_heartbeat.pkl')
    X_af, y_af = dataloader.prepare_input_challenge(AF_hrbt, save=True)
    print("Processing AA dataset...")
    ECG_AA = dataloader.load_arrhythmia_DB(AA_DATASET_DIR, save=True)
    X_aa, y_aa = dataloader.prepare_input_arrhythmia(ECG_AA, save=True)
    
    # Print the sizes of the processed data
    print(f"Processed AF signals: {len(X_af)}")
    print(f"Processed AF labels: {len(y_af)}")
    
    print(f"Processed AA signals: {len(X_aa)}")
    print(f"Processed AA labels: {len(y_aa)}")