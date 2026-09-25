import os
import random
import pandas as pd
import numpy as np
import wfdb
import ast
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Normalization
import matplotlib.pyplot as plt
from sklearn.metrics import multilabel_confusion_matrix
import time

# =============================================================================
# RANDOM SEEDS FOR REPRODUCIBILITY
# =============================================================================
SEED = 42

os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# -------------------------
# Setup: data formatting, loading, storage
# function for importing data
def load_raw_data(df, sampling_rate, path):
    if sampling_rate == 100:
        data = [wfdb.rdsamp(path+f) for f in df.filename_lr]
    else:
        data = [wfdb.rdsamp(path+f) for f in df.filename_hr]
    data = np.array([signal for signal, meta in data])
    return data

# You will need to change this to wherever you downloaded the data to
path = os.path.dirname(os.path.abspath(__file__)) + '/'
sampling_rate=100

#number of classes = 5: 
    #'NORM' = normal ECG; 
    #'MI' = Myocardial infarction; 
    #'CD' = conduction disturbance;
    #'STTC' = ST/T Change;
    #'HYP' = hypertrophy
classes = ['NORM', 'MI', 'CD', 'STTC', 'HYP']

# load and convert annotation data
Y = pd.read_csv(path+'ptbxl_database.csv', index_col='ecg_id')
Y.scp_codes = Y.scp_codes.apply(lambda x: ast.literal_eval(x))

# Load raw signal data using function defined at top
X = load_raw_data(Y, sampling_rate, path)

# Load scp_statements.csv for diagnosis
agg_df = pd.read_csv(path+'scp_statements.csv', index_col=0)
agg_df = agg_df[agg_df.diagnostic == 1]

def aggregate_diagnostic(y_dic):
    tmp = []
    for key in y_dic.keys():
        if key in agg_df.index:
            tmp.append(agg_df.loc[key].diagnostic_class)
    return list(set(tmp))

# Appending diagnosis to data frame Y 
Y['diagnostic_superclass'] = Y.scp_codes.apply(aggregate_diagnostic)

# Code diagnoses as an array of binary values
Z = pd.DataFrame(0, index = Y.index, columns = classes, dtype = 'int')
for i in Z.index:
    for k in Y.loc[i].diagnostic_superclass:
        Z.loc[i, k] = 1

# Calculate statistics here
# ------------------------------

# =============================================================================
# Task 3a: Calculate the number of cases of each diagnosis
# =============================================================================
cases_per_diagnosis = Z.sum()

print("\n--- Task 3a: Number of Cases per Diagnosis ---")
print(cases_per_diagnosis)
print("---------------------------------------------\n")

# =============================================================================
# Task 3b: Calculate average and standard deviation of age for each diagnosis
# =============================================================================
print("--- Task 3b: Age Statistics per Diagnosis ---")

for col in Z.columns:
    # Filter ages where the patient has the specific diagnosis (value == 1)
    ages = Y.loc[Z[col] == 1, 'age']
    
    mean_age = ages.mean()
    std_age = ages.std()
    
    print(f"Diagnosis: {col:<5} | Mean Age: {mean_age:.2f} years | Std Dev: {std_age:.2f} years")

print("---------------------------------------------\n")

# =============================================================================
# Task 3c: Calculate gender breakdown (men and women) for each diagnosis
# =============================================================================
print("--- Task 3c: Gender Distribution per Diagnosis ---")

# Mapping sex values (In PTB-XL: 0 = Male, 1 = Female)
gender_labels = {0: 'Male', 1: 'Female'}

for col in Z.columns:
    # Filter sex column where the patient has the specific diagnosis (value == 1)
    sex_counts = Y.loc[Z[col] == 1, 'sex'].map(gender_labels).value_counts()
    
    males = sex_counts.get('Male', 0)
    females = sex_counts.get('Female', 0)
    
    print(f"Diagnosis: {col:<5} | Men: {males:<5} | Women: {females:<5}")

print("---------------------------------------------\n")

# =============================================================================
# Task 3d: Additional Metadata Analysis (Weight by Diagnosis)
# Selected Feature: 'weight' (Patient weight in kg)
# =============================================================================
print("--- Task 3d: Weight Statistics per Diagnosis ---")

for col in Z.columns:
    # Filter weight where the patient has the specific diagnosis (value == 1)
    weights = Y.loc[Z[col] == 1, 'weight']
    
    mean_weight = weights.mean()
    std_weight = weights.std()
    
    print(f"Diagnosis: {col:<5} | Mean Weight: {mean_weight:.2f} kg | Std Dev: {std_weight:.2f} kg")

print("---------------------------------------------\n")

# Set plot style using standard matplotlib
plt.style.use('ggplot')

# =============================================================================
# Task 3a: Number of cases per diagnosis
# =============================================================================
cases_per_diagnosis = Z.sum()

print("\n--- Task 3a: Number of Cases per Diagnosis ---")
print(cases_per_diagnosis)
print("---------------------------------------------\n")

plt.figure(figsize=(8, 4))
bars = plt.bar(cases_per_diagnosis.index, cases_per_diagnosis.values, color='#2b5c8f')
plt.title("Task 3a: Total Cases per Diagnosis Superclass")
plt.xlabel("Diagnosis Class")
plt.ylabel("Number of Cases")

# Add numbers on top of bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 100, int(yval), ha='center', va='bottom')

plt.tight_layout()
plt.show()

# =============================================================================
# Task 3b: Average and standard deviation of age at each diagnosis
# =============================================================================
print("--- Task 3b: Age Statistics per Diagnosis ---")
age_means = []
age_stds = []
diagnoses = list(Z.columns)

for col in diagnoses:
    ages = Y.loc[Z[col] == 1, 'age']
    m_age = ages.mean()
    s_age = ages.std()
    age_means.append(m_age)
    age_stds.append(s_age)
    print(f"Diagnosis: {col:<5} | Mean Age: {m_age:.2f} years | Std Dev: {s_age:.2f} years")

print("---------------------------------------------\n")

plt.figure(figsize=(8, 4))
plt.bar(diagnoses, age_means, yerr=age_stds, capsize=5, color='#4682b4', edgecolor='black')
plt.title("Task 3b: Mean Age and Standard Deviation by Diagnosis")
plt.xlabel("Diagnosis Class")
plt.ylabel("Age (Years)")
plt.tight_layout()
plt.show()

# =============================================================================
# Task 3c: Gender distribution per diagnosis (Men vs Women)
# =============================================================================
print("--- Task 3c: Gender Distribution per Diagnosis ---")
gender_labels = {0: 'Male', 1: 'Female'}

males_list = []
females_list = []

for col in diagnoses:
    sex_counts = Y.loc[Z[col] == 1, 'sex'].map(gender_labels).value_counts()
    m = sex_counts.get('Male', 0)
    f = sex_counts.get('Female', 0)
    males_list.append(m)
    females_list.append(f)
    print(f"Diagnosis: {col:<5} | Men: {m:<5} | Women: {f:<5}")

print("---------------------------------------------\n")

x = np.arange(len(diagnoses))
width = 0.35

plt.figure(figsize=(8, 4))
plt.bar(x - width/2, males_list, width, label='Men (Male)', color='#2b5c8f')
plt.bar(x + width/2, females_list, width, label='Women (Female)', color='#e07a5f')
plt.xlabel("Diagnosis Class")
plt.ylabel("Count")
plt.title("Task 3c: Gender Breakdown per Diagnosis")
plt.xticks(x, diagnoses)
plt.legend()
plt.tight_layout()
plt.show()

# =============================================================================
# Task 3d: Additional Metadata Analysis (Weight by Diagnosis)
# =============================================================================
print("--- Task 3d: Weight Statistics per Diagnosis ---")
weight_means = []
weight_stds = []

for col in diagnoses:
    weights = Y.loc[Z[col] == 1, 'weight']
    m_wt = weights.mean()
    s_wt = weights.std()
    weight_means.append(m_wt)
    weight_stds.append(s_wt)
    print(f"Diagnosis: {col:<5} | Mean Weight: {m_wt:.2f} kg | Std Dev: {s_wt:.2f} kg")

print("---------------------------------------------\n")

plt.figure(figsize=(8, 5))

# Plot bars without standard deviation error bars if you want to emphasize ONLY mean differences, 
# or keep yerr=weight_stds if error bars are required.
bars = plt.bar(diagnoses, weight_means, capsize=5, color='#2a9d8f', edgecolor='black')

plt.title("Task 3d: Mean Weight by Diagnosis (Zoomed Y-Axis)")
plt.xlabel("Diagnosis Class")
plt.ylabel("Weight (kg)")

# -----------------------------------------------------------------------------
# Adjust Y-axis limits to zoom in on the differences between means
# -----------------------------------------------------------------------------
min_val = min(weight_means)
max_val = max(weight_means)
plt.ylim(min_val - 2, max_val + 2)  # Adjust range around min and max mean weights

# Add numerical values on top of each bar for extra clarity
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.2, f'{yval:.2f} kg', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()

# ------------------------------
# Split data into train and test

# strat_fold is a random number 1-10 assigned by the creators of the dataset specifically for the purpose of splitting data into test and train datasets.
test_fold_max = 1 

# Include metadata of your choice; comment if not using
#meta_data = np.array([Y.weight]) # fill in your choice of metadata here; you can copy/paste more copies below to add more variables
#meta_data = np.repeat(meta_data, 1000, axis = 0)
#meta_data = meta_data.T
#X = np.dstack((X,meta_data))
# Remove NaN and assign value = 0
#X = np.nan_to_num(X) 
# Normalize ECG data and metadata (otherwise orders of magnitude difference in size)
#normalize_layer = Normalization(axis=-1)
#normalize_layer.adapt(X)

# Training data
X_train = X[np.where(Y.strat_fold <= test_fold_max)]
y_train = Z[(Y.strat_fold <= test_fold_max)]
# Test data
X_test = X[np.where(Y.strat_fold > test_fold_max)]
y_test = Z[Y.strat_fold > test_fold_max]

# Create tensor dataset from raw data
dataset = tf.data.Dataset.from_tensor_slices((X_train,y_train)).batch(1)
eval_dataset = tf.data.Dataset.from_tensor_slices((X_test, y_test)).batch(1)

# ------------------------------
# Model 

# Create a model with three layers: 1D CNN; 1D CNN; Dense
model = keras.Sequential([
 #   normalize_layer, # comment this line out if no metadata
    Conv1D(
        32, 5, 
        activation='relu', 
        kernel_initializer=tf.keras.initializers.GlorotUniform(seed=SEED)
        ),
    MaxPooling1D(2),   
    Conv1D(
        64, 3, 
        activation='relu', 
        kernel_initializer=tf.keras.initializers.GlorotUniform(seed=SEED)
    ),
    MaxPooling1D(2),
    # Data needs to be "flattened" before running through a dense NN
    Flatten(),               
    # Final layer needs to match the shape of the output. 
    # Sigmoid activation is for binary (Y/N) outputs
    Dense(
        Z.shape[-1], 
        activation="sigmoid", 
        kernel_initializer=tf.keras.initializers.GlorotUniform(seed=SEED)
    )                
])              

# Tell the model what to optimize for
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['binary_accuracy', 'Precision', 'Recall'])

# ------------------------------
# Record training start time
start_time = time.time()
print(f"--- Model Training Started at: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))} ---")

# Run
epochs_count = 10  

# Run model training using the variable
model.fit(dataset, epochs=epochs_count)

# Save the trained weights dynamically
weights_filename = f"ecg_weights_fold{test_fold_max}_ep{epochs_count}.weights.h5"

model.save_weights(path + weights_filename)
print(f"--> Saved weights for this condition to: {path + weights_filename}")

# Record training end time & compute total duration
end_time = time.time()
training_duration = end_time - start_time
print(f"\n--- Model Training Finished at: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))} ---")
print(f"Total Model Training Time: {training_duration:.2f} seconds ({training_duration / 60:.2f} minutes)\n")

# Report out metrics from model.compile; binary_accuracy is raw overall accuracy
accuracy_score = model.evaluate(eval_dataset, return_dict=True)

# Make predictions for the test data
predictions = model.predict(X_test)

# Find the locations of maximum certainty
max_locations = np.argmax(predictions, axis=1)
predicted_classes_max = np.zeros(predictions.shape).astype(int)
length = predictions.shape[0]
for i in range(length):
    predicted_classes_max[i,max_locations[i]] = 1

# Also find locations where certainty > threshold (to account for multiple diagnoses)
# You can change this threshold if you like
predicted_classes_thresh = (predictions > 0.6).astype(int)

# Union of "best" and "all other good" prediction matrices
all_predictions = predicted_classes_max | predicted_classes_thresh

# Confusion matrix
mlcm = multilabel_confusion_matrix(y_test, all_predictions)
print (mlcm)



