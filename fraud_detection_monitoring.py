{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "f72fd296",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Credit Card Fraud Detection Monitoring Pipeline\n",
    "# Author: Lohit Sai Thota\n",
    "\n",
    "import pandas as pd\n",
    "import numpy as np\n",
    "import time\n",
    "import warnings\n",
    "warnings.filterwarnings(\"ignore\")\n",
    "\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.preprocessing import StandardScaler\n",
    "from sklearn.ensemble import RandomForestClassifier"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 2,
   "id": "7327eb43",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Dataset loaded successfully\n",
      "Shape: (910, 31)\n"
     ]
    }
   ],
   "source": [
    "# --------------------------------------------------\n",
    "# 1. LOAD DATA\n",
    "# --------------------------------------------------\n",
    "try:\n",
    "    df = pd.read_csv(\"Credit card fraud detection.csv\")\n",
    "    print(\"Dataset loaded successfully\")\n",
    "    print(\"Shape:\", df.shape)\n",
    "except FileNotFoundError:\n",
    "    print(\"Error: File not found. Please check the file name.\")\n",
    "    exit()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "4bdfcd25",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "--- DATA VALIDATION ---\n",
      "Missing Values:\n",
      "Time      0\n",
      "V1        0\n",
      "V2        0\n",
      "V3        0\n",
      "V4        0\n",
      "V5        0\n",
      "V6        0\n",
      "V7        0\n",
      "V8        0\n",
      "V9        0\n",
      "V10       0\n",
      "V11       0\n",
      "V12       0\n",
      "V13       0\n",
      "V14       0\n",
      "V15       0\n",
      "V16       0\n",
      "V17       0\n",
      "V18       0\n",
      "V19       0\n",
      "V20       0\n",
      "V21       0\n",
      "V22       0\n",
      "V23       0\n",
      "V24       0\n",
      "V25       0\n",
      "V26       0\n",
      "V27       0\n",
      "V28       0\n",
      "Amount    0\n",
      "Class     0\n",
      "dtype: int64\n",
      "Duplicate rows: 7\n"
     ]
    }
   ],
   "source": [
    "# --------------------------------------------------\n",
    "# 2. DATA VALIDATION\n",
    "# --------------------------------------------------\n",
    "print(\"\\n--- DATA VALIDATION ---\")\n",
    "\n",
    "# Checking for missing values to ensure data quality\n",
    "print(\"Missing Values:\")\n",
    "print(df.isnull().sum())\n",
    "\n",
    "# Checking duplicates to avoid biased model training\n",
    "duplicates = df.duplicated().sum()\n",
    "print(\"Duplicate rows:\", duplicates)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 4,
   "id": "a01f626a",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "Data cleaned and scaled\n"
     ]
    }
   ],
   "source": [
    "# --------------------------------------------------\n",
    "# 3. CLEAN DATA\n",
    "# --------------------------------------------------\n",
    "\n",
    "# Removing duplicate rows to improve model accuracy\n",
    "df = df.drop_duplicates()\n",
    "\n",
    "# Scaling Time and Amount to normalize values\n",
    "# This helps the model perform better and converge faster\n",
    "scaler = StandardScaler()\n",
    "df[[\"Time\", \"Amount\"]] = scaler.fit_transform(df[[\"Time\", \"Amount\"]])\n",
    "\n",
    "print(\"\\nData cleaned and scaled\")\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "id": "f815512a",
   "metadata": {},
   "outputs": [],
   "source": [
    "# --------------------------------------------------\n",
    "# 4. FEATURE AND TARGET SEPARATION\n",
    "# --------------------------------------------------\n",
    "\n",
    "# Separating features (X) and target (y)\n",
    "# 'Class' is the target variable (fraud or not)\n",
    "X = df.drop(\"Class\", axis=1)\n",
    "y = df[\"Class\"]\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 6,
   "id": "41a9c228",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "Train/Test split completed\n",
      "Train shape: (722, 30)\n",
      "Test shape: (181, 30)\n"
     ]
    }
   ],
   "source": [
    "# --------------------------------------------------\n",
    "# 5. TRAIN-TEST SPLIT\n",
    "# --------------------------------------------------\n",
    "\n",
    "# Splitting data into training and testing sets\n",
    "# Stratify ensures fraud distribution is balanced in both sets\n",
    "X_train, X_test, y_train, y_test = train_test_split(\n",
    "    X,\n",
    "    y,\n",
    "    test_size=0.2,\n",
    "    random_state=42,\n",
    "    stratify=y\n",
    ")\n",
    "\n",
    "print(\"\\nTrain/Test split completed\")\n",
    "print(\"Train shape:\", X_train.shape)\n",
    "print(\"Test shape:\", X_test.shape)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 7,
   "id": "927108b4",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "Model trained successfully\n"
     ]
    }
   ],
   "source": [
    "# --------------------------------------------------\n",
    "# 6. MODEL TRAINING\n",
    "# --------------------------------------------------\n",
    "\n",
    "# Random Forest is used because:\n",
    "# - It handles imbalanced datasets well\n",
    "# - Captures complex non-linear relationships\n",
    "# - Reduces overfitting compared to single decision trees\n",
    "model = RandomForestClassifier(\n",
    "    n_estimators=100,\n",
    "    class_weight=\"balanced\",\n",
    "    random_state=42,\n",
    "    n_jobs=-1\n",
    ")\n",
    "\n",
    "model.fit(X_train, y_train)\n",
    "print(\"\\nModel trained successfully\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 8,
   "id": "265839ee",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "Baseline statistics calculated\n"
     ]
    }
   ],
   "source": [
    "# --------------------------------------------------\n",
    "# 7. BASELINE STATISTICS\n",
    "# --------------------------------------------------\n",
    "\n",
    "# Calculating baseline statistics from training data\n",
    "# These are used later to detect data drift\n",
    "baseline_mean = X_train.mean()\n",
    "baseline_std = X_train.std()\n",
    "\n",
    "print(\"\\nBaseline statistics calculated\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 9,
   "id": "8fa3877a",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "New batch data loaded for monitoring\n"
     ]
    }
   ],
   "source": [
    "# --------------------------------------------------\n",
    "# 8. SIMULATE NEW INCOMING DATA\n",
    "# --------------------------------------------------\n",
    "\n",
    "# Using test data to simulate real-world incoming data batch\n",
    "new_data = X_test.copy()\n",
    "print(\"\\nNew batch data loaded for monitoring\")\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 10,
   "id": "198c468c",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "--- DRIFT CHECK ---\n",
      "Number of features with drift: 0\n"
     ]
    }
   ],
   "source": [
    "# --------------------------------------------------\n",
    "# 9. DRIFT DETECTION\n",
    "# --------------------------------------------------\n",
    "\n",
    "# Comparing current data with baseline to detect changes\n",
    "current_mean = new_data.mean()\n",
    "drift = abs(current_mean - baseline_mean)\n",
    "\n",
    "# If difference exceeds threshold, drift is detected\n",
    "drift_detected = (drift > 0.5).sum()\n",
    "\n",
    "print(\"\\n--- DRIFT CHECK ---\")\n",
    "print(\"Number of features with drift:\", drift_detected)\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 11,
   "id": "3381a9a0",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "--- PERFORMANCE MONITORING ---\n",
      "Prediction time (seconds): 0.0173\n",
      "Fraud prediction rate: 0.0\n"
     ]
    }
   ],
   "source": [
    "# --------------------------------------------------\n",
    "# 10. PREDICTION AND LATENCY TEST\n",
    "# --------------------------------------------------\n",
    "\n",
    "# Measuring how long the model takes to make predictions\n",
    "start_time = time.time()\n",
    "predictions = model.predict(new_data)\n",
    "end_time = time.time()\n",
    "\n",
    "latency = end_time - start_time\n",
    "\n",
    "# Fraud rate helps monitor if model predictions are reasonable\n",
    "fraud_rate = np.mean(predictions)\n",
    "\n",
    "print(\"\\n--- PERFORMANCE MONITORING ---\")\n",
    "print(\"Prediction time (seconds):\", round(latency, 4))\n",
    "print(\"Fraud prediction rate:\", round(fraud_rate, 6))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 12,
   "id": "665ee5a9",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "--- ALERT SYSTEM ---\n",
      "ALERT: Fraud detection rate is extremely low!\n"
     ]
    }
   ],
   "source": [
    "# --------------------------------------------------\n",
    "# 11. ALERT SYSTEM\n",
    "# --------------------------------------------------\n",
    "\n",
    "print(\"\\n--- ALERT SYSTEM ---\")\n",
    "\n",
    "# Alerts help identify potential issues in production\n",
    "if drift_detected > 0:\n",
    "    print(\"ALERT: Data drift detected!\")\n",
    "\n",
    "if fraud_rate < 0.001:\n",
    "    print(\"ALERT: Fraud detection rate is extremely low!\")\n",
    "\n",
    "if latency > 1:\n",
    "    print(\"ALERT: High prediction latency!\")\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 13,
   "id": "fe0b95c8",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "Monitoring report saved as 'monitoring_report.csv'\n"
     ]
    }
   ],
   "source": [
    "# --------------------------------------------------\n",
    "# 12. SAVE MONITORING REPORT\n",
    "# --------------------------------------------------\n",
    "\n",
    "# Saving key monitoring metrics for tracking system performance\n",
    "report = pd.DataFrame({\n",
    "    \"Metric\": [\"Drift Features\", \"Latency\", \"Fraud Rate\"],\n",
    "    \"Value\": [drift_detected, round(latency, 4), round(fraud_rate, 6)]\n",
    "})\n",
    "\n",
    "report.to_csv(\"monitoring_report.csv\", index=False)\n",
    "print(\"\\nMonitoring report saved as 'monitoring_report.csv'\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 14,
   "id": "5df684cb",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "Monitoring pipeline executed successfully.\n"
     ]
    }
   ],
   "source": [
    "# --------------------------------------------------\n",
    "# 13. FINAL OUTPUT\n",
    "# --------------------------------------------------\n",
    "\n",
    "print(\"\\nMonitoring pipeline executed successfully.\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "3cde1657",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.9.12"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
