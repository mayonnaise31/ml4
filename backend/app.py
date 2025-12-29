import flask
from flask import request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

app = flask.Flask(__name__)
CORS(app)

model = joblib.load('model/camera_price_prediction_model.pkl')
scaler = joblib.load('model/camera_price_scaler.pkl')
le = joblib.load('model/camera_brand_encoder.pkl')
selected_features = joblib.load('model/selected_features.pkl')

current_year = datetime.now().year

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json

        # Create DataFrame from input data
        new_df = pd.DataFrame([data])

        # Fill missing values
        for column in new_df.columns:
            if new_df[column].dtype == 'object':
                new_df[column].fillna(new_df[column].mode()[0] if not new_df[column].mode().empty else '', inplace=True)
            else:
                new_df[column].fillna(new_df[column].median(), inplace=True)

        # Feature engineering
        new_df['Brand'] = new_df['Model'].apply(lambda x: x.split()[0] if isinstance(x, str) else '')
        new_df['Camera_Age'] = current_year - new_df['Release date']
        new_df['Zoom_Ratio'] = (new_df['Zoom tele (T)'] / new_df['Zoom wide (W)']).replace([np.inf, -np.inf], np.nan).fillna(1)
        new_df['Resolution_Ratio'] = (new_df['Max resolution'] / new_df['Low resolution']).replace([np.inf, -np.inf], np.nan).fillna(1)
        new_df['Megapixels'] = new_df['Effective pixels'] / 1000000
        new_df['Weight_per_MP'] = (new_df['Weight (inc. batteries)'] / new_df['Megapixels']).replace([np.inf, -np.inf], np.nan).fillna(new_df['Weight (inc. batteries)'].median())
        new_df['Size_Efficiency'] = (new_df['Max resolution'] / new_df['Dimensions']).replace([np.inf, -np.inf], np.nan).fillna(0)

        # Encode brand
        if new_df['Brand'].iloc[0] not in le.classes_:
            new_df['Brand_Encoded'] = 0
        else:
            new_df['Brand_Encoded'] = le.transform(new_df['Brand'])

        # Brand dummies
        brand_dummies_new = pd.get_dummies(new_df['Brand'], prefix='Brand', drop_first=True)
        new_df = pd.concat([new_df, brand_dummies_new], axis=1)

        # Ensure all selected features are present
        for col in selected_features:
            if col not in new_df.columns:
                new_df[col] = 0

        new_df_selected = new_df[selected_features]

        new_df_scaled = scaler.transform(new_df_selected)

        prediction = model.predict(new_df_scaled)[0]

        tree_predictions = np.array([tree.predict(new_df_scaled)[0] for tree in model.estimators_])
        std_dev = np.std(tree_predictions)
        confidence_interval = (prediction - 1.96*std_dev, prediction + 1.96*std_dev)

        return jsonify({
            'predicted_price': float(prediction),
            'confidence_interval': [float(confidence_interval[0]), float(confidence_interval[1])]
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)