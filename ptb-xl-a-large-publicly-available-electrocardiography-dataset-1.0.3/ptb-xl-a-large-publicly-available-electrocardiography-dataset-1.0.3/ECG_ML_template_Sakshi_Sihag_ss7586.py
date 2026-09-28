import os
import random
import time
import ast
import pandas as pd
import numpy as np
import wfdb
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Normalization
from sklearn.metrics import multilabel_confusion_matrix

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

plt.style.use('ggplot')

# =============================================================================
# TASK 3a: NUMBER OF CASES PER DIAGNOSIS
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

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 100, int(yval), ha='center', va='bottom')

plt.tight_layout()
plt.show()

# =============================================================================
# TASK 3b: AGE STATISTICS PER DIAGNOSIS
# =============================================================================
print("--- Task 3b: Age Statistics per Diagnosis ---")
age_means, age_stds = [], []
diagnoses = list(Z.columns)

for col in diagnoses:
    ages = Y.loc[Z[col] == 1, 'age']
    m_age, s_age = ages.mean(), ages.std()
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
# TASK 3c: GENDER BREAKDOWN PER DIAGNOSIS
# =============================================================================
print("--- Task 3c: Gender Distribution per Diagnosis ---")
gender_labels = {0: 'Male', 1: 'Female'}
males_list, females_list = [], []

for col in diagnoses:
    sex_counts = Y.loc[Z[col] == 1, 'sex'].map(gender_labels).value_counts()
    m, f = sex_counts.get('Male', 0), sex_counts.get('Female', 0)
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
# TASK 3d: METADATA ANALYSIS (WEIGHT BY DIAGNOSIS)
# =============================================================================
print("--- Task 3d: Weight Statistics per Diagnosis ---")
weight_means, weight_stds = [], []

for col in diagnoses:
    weights = Y.loc[Z[col] == 1, 'weight']
    m_wt, s_wt = weights.mean(), weights.std()
    weight_means.append(m_wt)
    weight_stds.append(s_wt)
    print(f"Diagnosis: {col:<5} | Mean Weight: {m_wt:.2f} kg | Std Dev: {s_wt:.2f} kg")

print("---------------------------------------------\n")

plt.figure(figsize=(8, 5))
bars = plt.bar(diagnoses, weight_means, capsize=5, color='#2a9d8f', edgecolor='black')
plt.title("Task 3d: Mean Weight by Diagnosis")
plt.xlabel("Diagnosis Class")
plt.ylabel("Weight (kg)")

min_val, max_val = min(weight_means), max(weight_means)
plt.ylim(min_val - 2, max_val + 2)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.2, f'{yval:.2f} kg', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()

# ------------------------------
# Split data into train and test

# strat_fold is a random number 1-10 assigned by the creators of the dataset specifically for the purpose of splitting data into test and train datasets.
test_fold_max = 8 

f1_size = 32 

# Include metadata of your choice; comment if not using
meta_data = np.array([Y.age]) # fill in your choice of metadata here; you can copy/paste more copies below to add more variables
meta_data = np.repeat(meta_data, 1000, axis = 0)
meta_data = meta_data.T
X = np.dstack((X,meta_data))
# Remove NaN and assign value = 0
X = np.nan_to_num(X) 
# Normalize ECG data and metadata (otherwise orders of magnitude difference in size)
normalize_layer = Normalization(axis=-1)
normalize_layer.adapt(X)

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
    normalize_layer, # comment this line out if no metadata
    Conv1D(
        f1_size, 5, 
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

# Run
epochs_count = 10 

print("\n--- Training Condition F (with Age Metadata) ---")
start_time_f = time.time()  # Start timer

# Run model training using the variable
model.fit(dataset, epochs=epochs_count)

end_time_f = time.time()    # End timer
cond_f_duration_sec = end_time_f - start_time_f

weights_filename = f"ecg_weights_fold{test_fold_max}_ep{epochs_count}_f{f1_size}_age.weights.h5"
model.save_weights(path + weights_filename)
print(f"--> Saved Condition F weights to: {path + weights_filename}")
print(f"--> Condition F Training Time: {cond_f_duration_sec:.2f} s ({cond_f_duration_sec / 60:.2f} min)\n")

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

# =============================================================================
# TASK 4
# =============================================================================
print (mlcm)

'''
# Everything inside these triple quotes is ignored by Python during execution

# Task 6 loop code...

# =============================================================================
# TASK 6: COMPREHENSIVE EVALUATION LOOP FOR ALL 6 CONDITIONS
# =============================================================================

# Map recorded/known training runtimes (in seconds) for each condition
KNOWN_TRAINING_TIMES = {
    'a (10/90)': 98.76,
    'b (50/50)': 502.74,  
    'c (90/10)': 870.00,
    'd (50/50, 32ep)': 956.97,
    'e (50/50, 64f)': 599.59,
    'f (80/20)': 624.55
}

# Experimental settings: (Label, fold_max, ep_count, filter1_size)
CONDITIONS = [
    ('a (10/90)', 1, 10, 32),
    ('b (50/50)', 5, 10, 32),
    ('c (90/10)', 9, 10, 32),
    ('d (50/50, 32ep)', 5, 32, 32),
    ('e (50/50, 64f)', 5, 10, 64),
    ('f (80/20)', 8, 10, 32)
]

def compute_sensitivity_specificity(mlcm):
    sensitivities, specificities = {}, {}
    for idx, cls_name in enumerate(classes):
        TN, FP = mlcm[idx, 0, 0], mlcm[idx, 0, 1]
        FN, TP = mlcm[idx, 1, 0], mlcm[idx, 1, 1]
        
        sens = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        spec = TN / (TN + FP) if (TN + FP) > 0 else 0.0
        sensitivities[cls_name] = sens
        specificities[cls_name] = spec
    return sensitivities, specificities

summary_rows = []

print("="*70)
print("             FINAL EVALUATION REPORT FOR ALL CONDITIONS               ")
print("="*70 + "\n")

for label, fold_max, ep_count, f1_sz in CONDITIONS:
    tf.keras.backend.clear_session()

    # 1. Dynamic filename check
    fsize_name = f"ecg_weights_fold{fold_max}_ep{ep_count}_f{f1_sz}.weights.h5"
    standard_name = f"ecg_weights_fold{fold_max}_ep{ep_count}.weights.h5"

    if os.path.exists(path + fsize_name):
        w_file = fsize_name
    elif os.path.exists(path + standard_name):
        w_file = standard_name
    else:
        print(f"[SKIP] No weight file found for Condition {label} ({fsize_name} or {standard_name})")
        continue

    weight_path = path + w_file
    train_time_sec = KNOWN_TRAINING_TIMES.get(label, 0.0)

    # 2. Slice test dataset dynamically
    X_test_cond = X[np.where(Y.strat_fold > fold_max)]
    y_test_cond = Z[Y.strat_fold > fold_max]
    eval_dataset = tf.data.Dataset.from_tensor_slices((X_test_cond, y_test_cond)).batch(1)

    # 3. Rebuild model shell
    eval_model = keras.Sequential([
        Conv1D(f1_sz, 5, activation='relu', kernel_initializer=tf.keras.initializers.GlorotUniform(seed=SEED)),
        MaxPooling1D(2),   
        Conv1D(64, 3, activation='relu', kernel_initializer=tf.keras.initializers.GlorotUniform(seed=SEED)),
        MaxPooling1D(2),
        Flatten(),               
        Dense(Z.shape[-1], activation="sigmoid", kernel_initializer=tf.keras.initializers.GlorotUniform(seed=SEED))                
    ])
    eval_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['binary_accuracy'])
    eval_model.build(input_shape=(None, X_test_cond.shape[1], X_test_cond.shape[2]))
    
    # 4. Load weights
    eval_model.load_weights(weight_path)

    # 5. Evaluate Overall Accuracy
    eval_res = eval_model.evaluate(eval_dataset, verbose=0)
    overall_acc = eval_res[1] * 100

    # 6. Generate predictions
    predictions = eval_model.predict(X_test_cond, verbose=0)
    max_locations = np.argmax(predictions, axis=1)
    predicted_classes_max = np.zeros(predictions.shape).astype(int)
    for i in range(predictions.shape[0]):
        predicted_classes_max[i, max_locations[i]] = 1
    predicted_classes_thresh = (predictions > 0.6).astype(int)
    all_predictions = predicted_classes_max | predicted_classes_thresh

    # 7. Compute confusion matrix, sensitivity, and specificity
    mlcm = multilabel_confusion_matrix(y_test_cond, all_predictions)
    sens, spec = compute_sensitivity_specificity(mlcm)

    # Detailed Print
    print("-" * 70)
    print(f"CONDITION {label.upper()}")
    print(f"Weight File Loaded: {w_file}")
    print(f"Training Time:      {train_time_sec:.2f} s ({train_time_sec/60:.2f} min)")
    print(f"Overall Accuracy:   {overall_acc:.2f}%")
    print("-" * 70)
    print("Multilabel Confusion Matrix:")
    print(mlcm)
    print("-" * 70)
    print(f"{'Diagnosis':<10} | {'Sensitivity':<15} | {'Specificity':<15}")
    print("-" * 45)
    for cls in classes:
        print(f"{cls:<10} | {sens[cls]*100:6.2f}%         | {spec[cls]*100:6.2f}%")
    print("-" * 70 + "\n")

    # Store formatted row for Master Summary Table
    row = {
        'Condition': label,
        'Time (min)': f"{train_time_sec/60:.2f}",
        'Accuracy': f"{overall_acc:.2f}%"
    }
    for cls in classes:
        row[f'{cls}_Sens'] = f"{sens[cls]*100:.2f}%"
        row[f'{cls}_Spec'] = f"{spec[cls]*100:.2f}%"
    summary_rows.append(row)

# Master Summary DataFrame Output
df_summary = pd.DataFrame(summary_rows)
print("\n================ MASTER PERFORMANCE SUMMARY TABLE ================")
print(df_summary.to_string(index=False))
'''
# =============================================================================
# TASK 7
# =============================================================================
# Compute per-class Sensitivity and Specificity
def compute_sensitivity_specificity(mlcm):
    sensitivities, specificities = {}, {}
    for idx, cls_name in enumerate(classes):
        TN, FP = mlcm[idx, 0, 0], mlcm[idx, 0, 1]
        FN, TP = mlcm[idx, 1, 0], mlcm[idx, 1, 1]
        
        sens = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        spec = TN / (TN + FP) if (TN + FP) > 0 else 0.0
        sensitivities[cls_name] = sens
        specificities[cls_name] = spec
    return sensitivities, specificities

sens_q7, spec_q7 = compute_sensitivity_specificity(mlcm)

print("\n" + "=" * 60)
print("       QUESTION 7 PERFORMANCE REPORT (CONDITION F + AGE)       ")
print("=" * 60)
print(f"Overall Accuracy: {accuracy_score['binary_accuracy']*100:.2f}%\n")
print(f"{'Diagnosis':<10} | {'Sensitivity':<15} | {'Specificity':<15}")
print("-" * 45)
for cls in classes:
    print(f"{cls:<10} | {sens_q7[cls]*100:6.2f}%         | {spec_q7[cls]*100:6.2f}%")
print("=" * 60 + "\n")