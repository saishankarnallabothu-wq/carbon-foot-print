from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Dropout, Conv1D, MaxPooling1D, Flatten, Reshape
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.losses import MeanSquaredError
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import tensorflow as tf
import uuid
from flask import send_from_directory
import seaborn as sns

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["file"]
        if file:
            df = pd.read_csv(file)

            # Detect target column
            target_col = [col for col in df.columns if "Emission Factor" in col][0]
            df = df.dropna(subset=[target_col])
            df = df[['2017 NAICS Title', 'GHG', 'Unit', '2017 NAICS Code', target_col]]

            # Encode categorical
            cat_cols = ['2017 NAICS Title', 'GHG', 'Unit']
            label_encoders = {}
            for col in cat_cols:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                label_encoders[col] = le

            # Normalize numeric
            scaler = MinMaxScaler()
            df[['2017 NAICS Code', target_col]] = scaler.fit_transform(df[['2017 NAICS Code', target_col]])

            # Train/test split
            X = df.drop(columns=[target_col])
            y = df[target_col]
            X_np = np.array(X)
            X_reshaped = X_np.reshape((X_np.shape[0], 1, X_np.shape[1]))
            y_np = np.array(y)

            X_train, X_test, y_train, y_test = train_test_split(X_reshaped, y_np, test_size=0.2, random_state=42)

            # Model
            input_layer = Input(shape=(1, X_train.shape[2]))
            cnn = Conv1D(filters=64, kernel_size=1, activation='relu')(input_layer)
            cnn = MaxPooling1D(pool_size=1)(cnn)
            cnn = Flatten()(cnn)
            cnn = Reshape((1, cnn.shape[1]))(cnn)
            lstm = LSTM(64, return_sequences=False)(cnn)
            dense = Dense(32, activation='relu')(lstm)
            dropout = Dropout(0.2)(dense)
            output = Dense(1, activation='linear')(dropout)

            model = Model(inputs=input_layer, outputs=output)
            model.compile(optimizer=Adam(learning_rate=0.001), loss=MeanSquaredError(), metrics=["mae"])

            early_stopping = EarlyStopping(patience=5, restore_best_weights=True)
            history = model.fit(X_train, y_train, validation_split=0.2, epochs=50, batch_size=32, callbacks=[early_stopping], verbose=0)

            # Evaluation
            loss, mae = model.evaluate(X_test, y_test, verbose=0)
            y_pred = model.predict(X_test).flatten()
            pseudo_accuracy = (1 - mae) * 100

            # Model summary as text
            model_summary = []
            model.summary(print_fn=lambda x: model_summary.append(x))
            model_summary_text = "\n".join(model_summary)

            # Plot graphs
            plot_id = str(uuid.uuid4())
            loss_path = f"static/loss_{plot_id}.png"
            mae_path = f"static/mae_{plot_id}.png"

            plt.figure()
            plt.plot(history.history['loss'], label='Train Loss')
            plt.plot(history.history['val_loss'], label='Val Loss')
            plt.title('Loss Over Epochs')
            plt.xlabel('Epoch')
            plt.ylabel('MSE')
            plt.legend()
            plt.grid()
            plt.savefig(loss_path)
            plt.close()

            plt.figure()
            plt.plot(history.history['mae'], label='Train MAE')
            plt.plot(history.history['val_mae'], label='Val MAE')
            plt.title('MAE Over Epochs')
            plt.xlabel('Epoch')
            plt.ylabel('MAE')
            plt.legend()
            plt.grid()
            plt.savefig(mae_path)
            plt.close()

            return render_template("index.html",
                                   dataset_shape=df.shape,
                                   columns=df.columns.tolist(),
                                   model_summary=model_summary_text,
                                   test_mae=round(mae, 4),
                                   accuracy=round(pseudo_accuracy, 2),
                                   loss_graph=loss_path,
                                   mae_graph=mae_path)

    return render_template("index.html")

@app.route("/analysis")
def analysis():
    dataset_path = "SupplyChainGHGEmissionFactors_v1.3.0_NAICS_CO2e_USD2022.csv"
    
    try:
        df = pd.read_csv(dataset_path)
    except Exception as e:
        return render_template("analysis.html", error=f"Error loading dataset: {e}")

    target_col = [col for col in df.columns if "Emission Factor" in col][0]
    df = df.dropna(subset=[target_col])
    save_prefix = str(uuid.uuid4())

    # ========== Plot 1: Emission Factor Distribution ==========
    plt.figure(figsize=(8, 5))
    sns.histplot(df[target_col], kde=True, bins=30)
    plt.title("GHG Emission Factor Distribution")
    dist_path = f"static/dist_{save_prefix}.png"
    plt.savefig(dist_path)
    plt.close()

    # ========== Plot 2: Boxplot by GHG Type ==========
    plt.figure(figsize=(8, 5))
    sns.boxplot(x="GHG", y=target_col, data=df)
    plt.title("Emission Factor by GHG Type")
    ghg_box_path = f"static/ghg_box_{save_prefix}.png"
    plt.savefig(ghg_box_path)
    plt.close()

    # ========== Plot 3: Barplot by NAICS Title (Top 10) ==========
    top_titles = df['2017 NAICS Title'].value_counts().head(10).index
    subset = df[df['2017 NAICS Title'].isin(top_titles)]
    grouped = subset.groupby('2017 NAICS Title')[target_col].mean().sort_values()

    plt.figure(figsize=(10, 6))
    sns.barplot(x=grouped.values, y=grouped.index)
    plt.title("Average Emission by NAICS Title")
    naics_bar_path = f"static/naics_bar_{save_prefix}.png"
    plt.savefig(naics_bar_path)
    plt.close()

    # ========== Plot 4: Line Plot of Emission vs NAICS Code ==========
    sorted_df = df.sort_values('2017 NAICS Code')
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=sorted_df, x='2017 NAICS Code', y=target_col)
    plt.title("Emission Factor by NAICS Code")
    line_path = f"static/lineplot_{save_prefix}.png"
    plt.savefig(line_path)
    plt.close()

    # ========== Plot 5: Correlation Heatmap ==========
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.select_dtypes(include=np.number).corr(), annot=True, cmap="coolwarm")
    heatmap_path = f"static/heatmap_{save_prefix}.png"
    plt.savefig(heatmap_path)
    plt.close()

    return render_template("analysis.html",
                           shape=df.shape,
                           columns=df.columns.tolist(),
                           plots=[
                               ("GHG Emission Factor Distribution", dist_path),
                               ("Boxplot by GHG Type", ghg_box_path),
                               ("Average Emission by NAICS Title", naics_bar_path),
                               ("Emission Factor by NAICS Code", line_path),
                               ("Correlation Heatmap", heatmap_path)
                           ])


if __name__ == "__main__":
    app.run(debug=True)
