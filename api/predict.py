import json
import sys
import os
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from http.server import BaseHTTPRequestHandler

# Add the backend directory to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'backend'))

def load_model_files():
    """Load all model files from the backend directory"""
    model_dir = os.path.join(os.path.dirname(__file__), '..', 'backend', 'model')
    
    try:
        model = joblib.load(os.path.join(model_dir, 'camera_price_prediction_model.pkl'))
        scaler = joblib.load(os.path.join(model_dir, 'camera_price_scaler.pkl'))
        le = joblib.load(os.path.join(model_dir, 'camera_brand_encoder.pkl'))
        selected_features = joblib.load(os.path.join(model_dir, 'selected_features.pkl'))
        
        return model, scaler, le, selected_features
    except Exception as e:
        raise Exception(f"Error loading model files: {str(e)}")

def predict_camera_price(data):
    """Predict camera price based on input data"""
    model, scaler, le, selected_features = load_model_files()
    current_year = datetime.now().year
    
    try:
        # Create DataFrame from input data
        new_df = pd.DataFrame([data])
        
        # Fill missing values
        for column in new_df.columns:
            if new_df[column].dtype == 'object':
                if not new_df[column].mode().empty:
                    new_df[column].fillna(new_df[column].mode()[0], inplace=True)
                else:
                    new_df[column].fillna('', inplace=True)
            else:
                new_df[column].fillna(new_df[column].median(), inplace=True)
        
        # Feature engineering
        new_df['Brand'] = new_df['Model'].apply(lambda x: x.split()[0] if isinstance(x, str) else '')
        new_df['Camera_Age'] = current_year - new_df['Release date']
        
        # Handle division by zero and infinity
        zoom_wide = new_df['Zoom wide (W)'].replace(0, 1)  # Replace 0 with 1 to avoid division by zero
        new_df['Zoom_Ratio'] = (new_df['Zoom tele (T)'] / zoom_wide).replace([np.inf, -np.inf], np.nan).fillna(1)
        
        low_res = new_df['Low resolution'].replace(0, 1)  # Replace 0 with 1 to avoid division by zero
        new_df['Resolution_Ratio'] = (new_df['Max resolution'] / low_res).replace([np.inf, -np.inf], np.nan).fillna(1)
        
        new_df['Megapixels'] = new_df['Effective pixels'] / 1000000
        
        # Handle weight per megapixel calculation
        megapixels = new_df['Megapixels'].replace(0, 1)  # Replace 0 with 1 to avoid division by zero
        new_df['Weight_per_MP'] = (new_df['Weight (inc. batteries)'] / megapixels).replace([np.inf, -np.inf], np.nan).fillna(new_df['Weight (inc. batteries)'].median())
        
        dimensions = new_df['Dimensions'].replace(0, 1)  # Replace 0 with 1 to avoid division by zero
        new_df['Size_Efficiency'] = (new_df['Max resolution'] / dimensions).replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # Encode brand
        if new_df['Brand'].iloc[0] in le.classes_:
            new_df['Brand_Encoded'] = le.transform(new_df['Brand'])
        else:
            new_df['Brand_Encoded'] = 0  # Default value for unknown brands
        
        # Brand dummies
        brand_dummies_new = pd.get_dummies(new_df['Brand'], prefix='Brand', drop_first=True)
        new_df = pd.concat([new_df, brand_dummies_new], axis=1)
        
        # Ensure all selected features are present
        for col in selected_features:
            if col not in new_df.columns:
                new_df[col] = 0
        
        # Select only the features used in the model
        new_df_selected = new_df[selected_features]
        
        # Scale the features
        new_df_scaled = scaler.transform(new_df_selected)
        
        # Make prediction
        prediction = model.predict(new_df_scaled)[0]
        
        # Get prediction interval (using standard deviation of predictions from all trees)
        tree_predictions = np.array([tree.predict(new_df_scaled)[0] for tree in model.estimators_])
        std_dev = np.std(tree_predictions)
        confidence_interval = (prediction - 1.96*std_dev, prediction + 1.96*std_dev)
        
        return {
            'predicted_price': float(prediction),
            'confidence_interval': [float(confidence_interval[0]), float(confidence_interval[1])]
        }
        
    except Exception as e:
        raise Exception(f"Error during prediction: {str(e)}")

def main_handler(request):
    """Main handler for Vercel serverless function"""
    if request['method'] == 'OPTIONS':
        return {
            'statusCode': 200,
            'headers': {
                'Access-Control-Allow-Origin': '*',
                'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
                'Access-Control-Allow-Headers': 'Content-Type',
            },
            'body': ''
        }
    
    if request['method'] == 'POST':
        try:
            # Parse the request body
            body = json.loads(request['body'])
            
            # Validate required fields
            required_fields = [
                'Model', 'Release date', 'Max resolution', 'Low resolution',
                'Effective pixels', 'Zoom wide (W)', 'Zoom tele (T)',
                'Dimensions', 'Weight (inc. batteries)'
            ]
            
            missing_fields = [field for field in required_fields if field not in body]
            if missing_fields:
                return {
                    'statusCode': 400,
                    'headers': {
                        'Access-Control-Allow-Origin': '*',
                        'Content-Type': 'application/json',
                    },
                    'body': json.dumps({
                        'error': f'Missing required fields: {missing_fields}'
                    })
                }
            
            # Convert numeric fields
            numeric_fields = [
                'Release date', 'Max resolution', 'Low resolution',
                'Effective pixels', 'Zoom wide (W)', 'Zoom tele (T)',
                'Dimensions', 'Weight (inc. batteries)'
            ]
            
            processed_data = body.copy()
            for field in numeric_fields:
                if field in processed_data:
                    try:
                        processed_data[field] = float(processed_data[field])
                    except (ValueError, TypeError):
                        return {
                            'statusCode': 400,
                            'headers': {
                                'Access-Control-Allow-Origin': '*',
                                'Content-Type': 'application/json',
                            },
                            'body': json.dumps({
                                'error': f'Invalid value for {field}. Must be a number.'
                            })
                        }
            
            # Make prediction
            result = predict_camera_price(processed_data)
            
            return {
                'statusCode': 200,
                'headers': {
                    'Access-Control-Allow-Origin': '*',
                    'Content-Type': 'application/json',
                },
                'body': json.dumps(result)
            }
            
        except json.JSONDecodeError:
            return {
                'statusCode': 400,
                'headers': {
                    'Access-Control-Allow-Origin': '*',
                    'Content-Type': 'application/json',
                },
                'body': json.dumps({
                    'error': 'Invalid JSON in request body'
                })
            }
        except Exception as e:
            return {
                'statusCode': 500,
                'headers': {
                    'Access-Control-Allow-Origin': '*',
                    'Content-Type': 'application/json',
                },
                'body': json.dumps({
                    'error': str(e)
                })
            }
    else:
        return {
            'statusCode': 405,
            'headers': {
                'Access-Control-Allow-Origin': '*',
                'Content-Type': 'application/json',
            },
            'body': json.dumps({
                'error': 'Method not allowed. Use POST method.'
            })
        }

# Vercel handler
def handler(request, context):
    return main_handler(request)
