# import numpy as np
# import pickle
# from utils.data_util import *
# from GAN_model import *

# if name == "main":
#     print("Loading data...")

#     # Load the AA dataset
#     X_train = pickle.load(open("X_train_aa.pkl", "rb"))
#     y = pickle.load(open("y_aa.pkl", "rb"))

#     # Initialize the DataLoader and filter only AF signals
#     dataloader = DataLoader()
#     X_train = dataloader.pick_type_only(X_train, y, 1)  # Pick AF ECG only (label = 1)

#     if X_train.size == 0:
#         raise ValueError("No AA signals found in the dataset. Check the label filtering.")

#     # GAN Training Parameters
#     EPOCHS = 10000
#     LATENT_SIZE = 100
#     SAVE_INTRIVAL = 100
#     SAVE_MODEL_INTERVAL = 1000
#     BATCH_SIZE = 128
#     INPUT_SHAPE = (180, 1)  # Shape for AF dataset
#     RANDOM_SINE = False
#     SCALE = 2
#     MINIBATCH = True  # Use minibatch discrimination to avoid mode collapse
#     SAVE_MODEL = True
#     SAVE_REPORT = True
#     GEN_VERSION = 0  # 0 = Default generator; 1-5 = Alternate generator versions

#     # Initialize the DCGAN model
#     dcgan = DCGAN(
#         INPUT_SHAPE, LATENT_SIZE, 
#         random_sine=RANDOM_SINE, 
#         scale=SCALE, 
#         minibatch=MINIBATCH, 
#         gen_version=GEN_VERSION
#     )

#     # Preprocess the training data
#     X_train = dcgan.specify_range(X_train, -2, 2) / 2  # Limit range to [-2, 2], then scale
#     X_train = X_train.reshape(-1, INPUT_SHAPE[0], INPUT_SHAPE[1])  # Reshape for input shape

#     print(f"Training with {X_train.shape[0]} signals...")

#     # Train the GAN
#     dcgan.train(
#         EPOCHS, X_train, BATCH_SIZE, 
#         SAVE_INTRIVAL, save=SAVE_MODEL, 
#         save_model_interval=SAVE_MODEL_INTERVAL, 
#         save_report=SAVE_REPORT
#     )

#     # Save the trained model after training completes
#     if SAVE_MODEL:
#         print("Saving trained model...")
#         dcgan.save_model("AA_model.keras")  # Save the final model to file

#     print("Training Complete!")


import numpy as np
import pickle
from utils.data_util import *
from GAN_model import *

def train_gan(X_path, y_path, label, model_name):
    print(f"\nLoading data for label {label}...")

    X_train = pickle.load(open(X_path, "rb"))
    y = pickle.load(open(y_path, "rb"))

    # Debug: Print unique labels in y
    unique_labels = np.unique(y)
    print(f"Unique labels in {y_path}: {unique_labels}")

    dataloader = DataLoader()
    X_train = dataloader.pick_type_only(X_train, y, label)

    if X_train.size == 0:
        raise ValueError(f"No signals found for label {label} in the dataset.")

    # GAN Training Parameters
    EPOCHS = 100
    LATENT_SIZE = 100
    SAVE_INTRIVAL = 100
    SAVE_MODEL_INTERVAL = 10
    BATCH_SIZE = 16
    INPUT_SHAPE = (180, 1)
    RANDOM_SINE = False
    SCALE = 2
    MINIBATCH = True
    SAVE_MODEL = True
    SAVE_REPORT = True
    GEN_VERSION = 0

    dcgan = DCGAN(
        INPUT_SHAPE, LATENT_SIZE, 
        random_sine=RANDOM_SINE, 
        scale=SCALE, 
        minibatch=MINIBATCH, 
        gen_version=GEN_VERSION
    )

    X_train = dcgan.specify_range(X_train, -2, 2) / 2
    X_train = X_train.reshape(-1, INPUT_SHAPE[0], INPUT_SHAPE[1])

    print(f"Training with {X_train.shape[0]} signals for label {label}...")

    dcgan.train(
        EPOCHS, X_train, BATCH_SIZE, 
        SAVE_INTRIVAL, save=SAVE_MODEL, 
        save_model_interval=SAVE_MODEL_INTERVAL, 
        save_report=SAVE_REPORT
    )

    if SAVE_MODEL:
        print(f"Saving trained model for label {label}...")
        dcgan.generator.save(os.path.join("save_model", model_name))

    print(f"Training Complete for label {label}!")

if __name__ == "__main__":
    # Train AF model (label=1)
    train_gan("X_train_af.pkl", "y_af.pkl", 1, "AF_model.keras")
    # Train AA model (label=2)
    train_gan("X_train_aa.pkl", "y_aa.pkl", 2, "AA_model.keras")