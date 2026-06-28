"""
Backend API for Student Performance Prediction
Integrates Flask API with ML model for predictions
"""

import joblib
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score
import os
import warnings

warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════
#  ML MODEL TRAINING & LOADING
# ═══════════════════════════════════════════════════════════════════════════

class MLModelHandler:
    """Handles ML model training, saving, and prediction"""
    
    def __init__(self, model_path='marks_percentage_prediction.pkl', data_path='attendance_survey.csv'):
        self.model_path = model_path
        self.data_path = data_path
        self.model = None
        self.label_encoders = {
            'sits_where': {'Back': 0, 'Middle': 1, 'Front': 2},
            'pays_attention': {'Rarely': 0, 'Sometimes': 1, 'Always': 2},
            'asks_doubts': {'No': 0, 'Yes': 1},
            'takes_notes': {'No': 0, 'Yes': 1},
            'teacher_interaction': {'Never': 0, 'Rarely': 1, 'Often': 2},
            'revisits_class_content': {'Never': 0, 'Sometimes': 1, 'Always': 2}
        }
    
    def encode_inputs(self, attendance_pct, sits_where, pays_attention, asks_doubts, 
                     takes_notes, teacher_interaction, revisits_class_content):
        """
        Encode categorical inputs to numeric values matching ML model training
        
        Args:
            All input parameters as provided by frontend
            
        Returns:
            numpy array ready for model prediction
        """
        try:
            features = np.array([[
                float(attendance_pct),
                self.label_encoders['sits_where'][sits_where],
                self.label_encoders['pays_attention'][pays_attention],
                self.label_encoders['asks_doubts'][asks_doubts],
                self.label_encoders['takes_notes'][takes_notes],
                self.label_encoders['teacher_interaction'][teacher_interaction],
                self.label_encoders['revisits_class_content'][revisits_class_content]
            ]])
            return features
        except Exception as e:
            raise ValueError(f"Error encoding inputs: {str(e)}")
    
    def train_model(self):
        """
        Train ML model from CSV data and save it
        Pipeline: StandardScaler → PolynomialFeatures → LinearRegression
        """
        print("🔄 Training ML model from data...")
        
        try:
            # Load data
            if not os.path.exists(self.data_path):
                raise FileNotFoundError(f"Data file not found: {self.data_path}")
            
            df = pd.read_csv(self.data_path)
            
            # Encode categorical variables
            for col, mapping in self.label_encoders.items():
                df[col] = df[col].map(mapping)
            
            # Prepare features and target
            feature_cols = ['attendance_pct', 'sits_where', 'pays_attention', 
                          'asks_doubts', 'takes_notes', 'teacher_interaction', 
                          'revisits_class_content']
            X = df[feature_cols].values
            y = df['marks_pct'].values
            
            # Train-test split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Create and train pipeline
            self.model = Pipeline([
                ('scaler', StandardScaler()),
                ('poly', PolynomialFeatures(degree=2, include_bias=False)),
                ('model', LinearRegression())
            ])
            
            self.model.fit(X_train, y_train)
            
            # Evaluate
            y_pred = self.model.predict(X_test)
            r2 = r2_score(y_test, y_pred)
            
            print(f"✅ Model trained successfully!")
            print(f"   R² Score: {r2:.4f}")
            print(f"   Training samples: {len(X_train)}, Test samples: {len(X_test)}")
            
            # Save model
            joblib.dump(self.model, self.model_path)
            print(f"💾 Model saved to: {self.model_path}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error training model: {str(e)}")
            return False
    
    def load_model(self):
        """Load pre-trained model from file"""
        try:
            if os.path.exists(self.model_path):
                self.model = joblib.load(self.model_path)
                print(f"✅ Model loaded from: {self.model_path}")
                return True
            else:
                print(f"⚠️  Model file not found. Training new model...")
                return self.train_model()
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            return False
    
    def predict(self, attendance_pct, sits_where, pays_attention, asks_doubts, 
               takes_notes, teacher_interaction, revisits_class_content):
        """
        Predict student marks percentage
        
        Returns:
            dict with predicted_marks and performance_level (High/Low)
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        try:
            # Encode inputs
            features = self.encode_inputs(
                attendance_pct, sits_where, pays_attention, asks_doubts,
                takes_notes, teacher_interaction, revisits_class_content
            )
            
            # Predict
            predicted_marks = float(self.model.predict(features)[0])
            
            # Classify as High (>60) or Low (<=60)
            performance_level = "High" if predicted_marks > 60 else "Low"
            
            # Ensure prediction is within reasonable bounds (0-100)
            predicted_marks = max(0, min(100, predicted_marks))
            
            return {
                'predicted_marks': round(predicted_marks, 2),
                'performance_level': performance_level,
                'rounded_marks': int(round(predicted_marks))
            }
            
        except Exception as e:
            raise ValueError(f"Error during prediction: {str(e)}")


# ═══════════════════════════════════════════════════════════════════════════
#  FLASK API SETUP
# ═══════════════════════════════════════════════════════════════════════════

app = Flask(__name__)
model_handler = MLModelHandler()

# Initialize model on startup
@app.before_request
def initialize():
    """Initialize model once when first request arrives"""
    if model_handler.model is None:
        model_handler.load_model()


# ─────────────────────────────────────────────────────────────────────────────
#  API ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'Student Performance Prediction API',
        'model_loaded': model_handler.model is not None
    }), 200


@app.route('/api/predict', methods=['POST'])
def predict_endpoint():
    """
    Prediction endpoint
    
    Expected JSON input:
    {
        "attendance_pct": 85,
        "sits_where": "Front",
        "pays_attention": "Always",
        "asks_doubts": "Yes",
        "takes_notes": "Yes",
        "teacher_interaction": "Often",
        "revisits_class_content": "Always"
    }
    
    Returns:
    {
        "success": true,
        "predicted_marks": 78.5,
        "performance_level": "High",
        "rounded_marks": 79,
        "message": "Prediction successful"
    }
    """
    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = [
            'attendance_pct', 'sits_where', 'pays_attention', 'asks_doubts',
            'takes_notes', 'teacher_interaction', 'revisits_class_content'
        ]
        
        missing_fields = [f for f in required_fields if f not in data]
        if missing_fields:
            return jsonify({
                'success': False,
                'error': f'Missing required fields: {", ".join(missing_fields)}'
            }), 400
        
        # Make prediction
        result = model_handler.predict(
            attendance_pct=data['attendance_pct'],
            sits_where=data['sits_where'],
            pays_attention=data['pays_attention'],
            asks_doubts=data['asks_doubts'],
            takes_notes=data['takes_notes'],
            teacher_interaction=data['teacher_interaction'],
            revisits_class_content=data['revisits_class_content']
        )
        
        return jsonify({
            'success': True,
            'predicted_marks': result['predicted_marks'],
            'performance_level': result['performance_level'],
            'rounded_marks': result['rounded_marks'],
            'message': 'Prediction successful'
        }), 200
        
    except ValueError as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Server error: {str(e)}'
        }), 500


@app.route('/api/train', methods=['POST'])
def train_model_endpoint():
    """
    Train model endpoint (optional - for retraining)
    """
    try:
        success = model_handler.train_model()
        
        if success:
            return jsonify({
                'success': True,
                'message': 'Model trained successfully'
            }), 200
        else:
            return jsonify({
                'success': False,
                'message': 'Failed to train model'
            }), 500
            
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# ─────────────────────────────────────────────────────────────────────────────
#  UTILITY FUNCTION FOR STREAMLIT INTEGRATION
# ─────────────────────────────────────────────────────────────────────────────

def get_ml_prediction(attendance_pct, sits_where, pays_attention, asks_doubts,
                     takes_notes, teacher_interaction, revisits_class_content):
    """
    Direct utility function (for Streamlit direct import without Flask)
    
    Usage in Streamlit:
        from backend import get_ml_prediction
        
        result = get_ml_prediction(
            attendance_pct=80,
            sits_where="Front",
            pays_attention="Always",
            asks_doubts="Yes",
            takes_notes="Yes",
            teacher_interaction="Often",
            revisits_class_content="Always"
        )
        
        print(result['predicted_marks'])
        print(result['performance_level'])
    """
    global model_handler
    
    if model_handler.model is None:
        model_handler.load_model()
    
    return model_handler.predict(
        attendance_pct, sits_where, pays_attention, asks_doubts,
        takes_notes, teacher_interaction, revisits_class_content
    )


# ═══════════════════════════════════════════════════════════════════════════
#  RUN FLASK APP
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🚀 Student Performance Prediction Backend Starting...")
    print("="*70)
    
    # Train model on first run
    if not os.path.exists(model_handler.model_path):
        print("\n📚 No pre-trained model found.")
        print("⏳ Training model from attendance_survey.csv...\n")
        model_handler.train_model()
    else:
        model_handler.load_model()
    
    print("\n" + "="*70)
    print("✅ Backend ready!")
    print("📍 API running on http://127.0.0.1:5000")
    print("📊 Health check: GET http://127.0.0.1:5000/api/health")
    print("🔮 Prediction endpoint: POST http://127.0.0.1:5000/api/predict")
    print("="*70 + "\n")
    
    # Run Flask app
    app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)
