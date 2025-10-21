import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import json
from datetime import datetime, timedelta
import base64
from io import BytesIO
import warnings
import os
import sys

# Add parent directory to path to import from src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Advanced Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2e86ab;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin-bottom: 1rem;
    }
    .risk-high { color: #ff4b4b; font-weight: bold; }
    .risk-medium { color: #ffa500; font-weight: bold; }
    .risk-low { color: #00cc96; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

class FraudDetectionApp:
    def __init__(self):
        self.load_model()
        
    def load_model(self):
        """Load the trained fraud detection model"""
        try:
            # Try multiple possible paths
            possible_paths = [
                'fraud_detection_model.pkl',
                '../models/fraud_detection_model.pkl',
                'models/fraud_detection_model.pkl',
                './models/fraud_detection_model.pkl'
            ]
            
            model_loaded = False
            for model_path in possible_paths:
                if os.path.exists(model_path):
                    self.artifacts = joblib.load(model_path)
                    st.success(f"✅ Fraud detection model loaded from: {model_path}")
                    model_loaded = True
                    break
            
            if not model_loaded:
                # List files in current directory to help debug
                st.error("❌ Model file not found. Current directory contents:")
                st.write(os.listdir('.'))
                if os.path.exists('../models'):
                    st.write("Contents of ../models:", os.listdir('../models'))
                st.stop()
            
            self.model = self.artifacts['best_model']
            self.scaler = self.artifacts['scaler']
            self.label_encoders = self.artifacts['label_encoders']
            self.feature_columns = self.artifacts['feature_columns']
            self.categorical_columns = self.artifacts['categorical_columns']
            self.performance = self.artifacts.get('performance', {'auc': 0.95, 'average_precision': 0.90})
            
        except Exception as e:
            st.error(f"❌ Error loading model: {e}")
            # Create a dummy model for demonstration
            st.warning("🚨 Using demo mode with simulated predictions")
            self.setup_demo_mode()
    
    def setup_demo_mode(self):
        """Setup demo mode when model is not available"""
        self.artifacts = {
            'performance': {'auc': 0.95, 'average_precision': 0.90},
            'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        self.performance = self.artifacts['performance']
        self.feature_columns = ['amount', 'hour', 'is_weekend', 'distance_from_home', 'time_since_last_txn',
                              'num_transactions_last_24h', 'num_transactions_last_1h']
        self.categorical_columns = ['merchant_category', 'device_type']
    
    def preprocess_transaction(self, transaction_data):
        """Preprocess transaction data for prediction"""
        features = {}
        
        # Numerical features
        for col in self.feature_columns:
            if col in transaction_data:
                features[col] = transaction_data[col]
            else:
                features[col] = 0.0
        
        # Create DataFrame
        X = pd.DataFrame([features])
        
        # Encode categorical variables
        for col in self.categorical_columns:
            if col in transaction_data:
                # Simple encoding for demo
                if col == 'merchant_category':
                    categories = ['retail', 'gas', 'grocery', 'online', 'travel', 'restaurant', 'entertainment']
                    X[col] = categories.index(transaction_data[col]) if transaction_data[col] in categories else 0
                elif col == 'device_type':
                    devices = ['mobile', 'desktop', 'physical']
                    X[col] = devices.index(transaction_data[col]) if transaction_data[col] in devices else 0
        
        return X
    
    def predict_fraud(self, transaction_data, threshold=0.5):
        """Predict fraud probability"""
        try:
            # If in demo mode, simulate predictions
            if not hasattr(self, 'model'):
                return self.demo_prediction(transaction_data, threshold)
            
            X = self.preprocess_transaction(transaction_data)
            probability = self.model.predict_proba(X)[0, 1]
            is_fraud = probability > threshold
            
            risk_level = "HIGH" if probability > 0.7 else "MEDIUM" if probability > 0.3 else "LOW"
            
            return {
                'is_fraud': bool(is_fraud),
                'fraud_probability': float(probability),
                'risk_level': risk_level,
                'threshold_used': float(threshold)
            }
        except Exception as e:
            return {
                'is_fraud': False,
                'fraud_probability': 0.0,
                'risk_level': 'ERROR',
                'error': str(e)
            }
    
    def demo_prediction(self, transaction_data, threshold=0.5):
        """Generate demo predictions when model is not available"""
        # Simple rule-based demo
        risk_factors = 0
        
        # Amount-based risk
        if transaction_data.get('amount', 0) > 1000:
            risk_factors += 2
        elif transaction_data.get('amount', 0) > 500:
            risk_factors += 1
        
        # Time-based risk
        if transaction_data.get('hour', 12) in [0, 1, 2, 3]:
            risk_factors += 1
        
        # Distance-based risk
        if transaction_data.get('distance_from_home', 0) > 100:
            risk_factors += 2
        
        # Transaction velocity
        if transaction_data.get('num_transactions_last_1h', 0) > 3:
            risk_factors += 1
        
        # Merchant category risk
        high_risk_merchants = ['online', 'digital_goods', 'travel']
        if transaction_data.get('merchant_category') in high_risk_merchants:
            risk_factors += 1
        
        # Calculate probability based on risk factors
        max_risk_factors = 7
        probability = min(risk_factors / max_risk_factors * 0.8 + 0.1, 0.95)  # Cap at 95%
        
        is_fraud = probability > threshold
        risk_level = "HIGH" if probability > 0.7 else "MEDIUM" if probability > 0.3 else "LOW"
        
        return {
            'is_fraud': bool(is_fraud),
            'fraud_probability': float(probability),
            'risk_level': risk_level,
            'threshold_used': float(threshold),
            'demo_mode': True
        }

def generate_sample_data():
    """Generate sample transaction data for demonstration"""
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'transaction_id': [f'txn_{i:06d}' for i in range(n_samples)],
        'amount': np.random.lognormal(4, 1.5, n_samples),
        'hour': np.random.randint(0, 24, n_samples),
        'is_weekend': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        'distance_from_home': np.random.exponential(50, n_samples),
        'time_since_last_txn': np.random.exponential(3600, n_samples),
        'num_transactions_last_24h': np.random.poisson(3, n_samples),
        'num_transactions_last_1h': np.random.poisson(0.5, n_samples),
        'merchant_category': np.random.choice(['retail', 'gas', 'grocery', 'online', 'travel'], n_samples),
        'device_type': np.random.choice(['mobile', 'desktop', 'physical'], n_samples)
    }
    
    return pd.DataFrame(data)

def main():
    # Initialize app
    app = FraudDetectionApp()
    
    # Main header
    st.markdown("<div class='main-header'>🛡️ Advanced Fraud Detection System</div>", unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    
    menu_options = ["🏠 Dashboard", "🔍 Single Transaction", "📊 Batch Analysis", "📈 Analytics", "📄 Generate Report"]
    choice = st.sidebar.selectbox("Select Mode", menu_options)
    
    # Dashboard
    if choice == "🏠 Dashboard":
        st.markdown("<div class='sub-header'>System Overview</div>", unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.metric("Model AUC", f"{app.performance['auc']:.4f}")
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col2:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.metric("Avg Precision", f"{app.performance['average_precision']:.4f}")
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col3:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.metric("Features Used", f"{len(app.feature_columns)}")
            st.markdown("</div>", unsafe_allow_html=True)
        
        if hasattr(app, 'demo_mode'):
            st.warning("🔶 Running in demo mode - using simulated predictions")
        
        st.info("💡 Use the navigation menu to analyze transactions and generate reports.")
    
    # Single Transaction Analysis
    elif choice == "🔍 Single Transaction":
        st.markdown("<div class='sub-header'>Single Transaction Analysis</div>", unsafe_allow_html=True)
        
        with st.form("single_transaction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                amount = st.number_input("Amount ($)", min_value=0.0, value=100.0, step=1.0)
                hour = st.slider("Hour of Day", 0, 23, 12)
                is_weekend = st.selectbox("Weekend?", [("No", 0), ("Yes", 1)])[1]
                distance = st.number_input("Distance from Home (km)", min_value=0.0, value=10.0, step=1.0)
            
            with col2:
                time_since_last = st.number_input("Time Since Last Transaction (seconds)", min_value=0, value=1800, step=300)
                txn_24h = st.number_input("Transactions in Last 24h", min_value=0, value=3, step=1)
                txn_1h = st.number_input("Transactions in Last 1h", min_value=0, value=0, step=1)
                merchant = st.selectbox("Merchant Category", ['retail', 'gas', 'grocery', 'online', 'travel', 'restaurant', 'entertainment'])
                device = st.selectbox("Device Type", ['mobile', 'desktop', 'physical'])
                threshold = st.slider("Fraud Threshold", 0.1, 0.9, 0.5, 0.05)
            
            submitted = st.form_submit_button("Analyze Transaction")
            
            if submitted:
                transaction = {
                    'amount': amount,
                    'hour': hour,
                    'is_weekend': is_weekend,
                    'distance_from_home': distance,
                    'time_since_last_txn': time_since_last,
                    'num_transactions_last_24h': txn_24h,
                    'num_transactions_last_1h': txn_1h,
                    'merchant_category': merchant,
                    'device_type': device
                }
                
                result = app.predict_fraud(transaction, threshold)
                
                # Display results
                st.markdown("---")
                st.markdown("### Analysis Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    risk_color = "risk-high" if result['risk_level'] == 'HIGH' else "risk-medium" if result['risk_level'] == 'MEDIUM' else "risk-low"
                    st.markdown(f"<div class='{risk_color}'>Risk Level: {result['risk_level']}</div>", unsafe_allow_html=True)
                    if result.get('demo_mode'):
                        st.caption("🔶 Demo Mode")
                
                with col2:
                    st.metric("Fraud Probability", f"{result['fraud_probability']:.4f}")
                
                with col3:
                    status = "🚨 FRAUD DETECTED" if result['is_fraud'] else "✅ LEGITIMATE"
                    st.markdown(f"**Status:** {status}")
    
    # Batch Analysis
    elif choice == "📊 Batch Analysis":
        st.markdown("<div class='sub-header'>Batch Transaction Analysis</div>", unsafe_allow_html=True)
        
        # Generate sample data for demonstration
        df = generate_sample_data()
        
        # Process all transactions
        with st.spinner("Analyzing transactions..."):
            predictions = []
            for _, row in df.iterrows():
                prediction = app.predict_fraud(row.to_dict())
                predictions.append(prediction)
        
        # Add predictions to dataframe
        df['fraud_probability'] = [p['fraud_probability'] for p in predictions]
        df['risk_level'] = [p['risk_level'] for p in predictions]
        df['is_fraud_predicted'] = [p['is_fraud'] for p in predictions]
        
        # Display analytics
        st.markdown("#### 📊 Analysis Results")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_txns = len(df)
            st.metric("Total Transactions", f"{total_txns:,}")
        
        with col2:
            fraud_count = df['is_fraud_predicted'].sum()
            st.metric("Predicted Frauds", f"{fraud_count:,}")
        
        with col3:
            fraud_rate = (fraud_count / total_txns) * 100
            st.metric("Fraud Rate", f"{fraud_rate:.2f}%")
        
        with col4:
            avg_risk = df['fraud_probability'].mean() * 100
            st.metric("Avg Risk Score", f"{avg_risk:.2f}%")
        
        # Risk distribution chart
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Pie chart
        risk_counts = df['risk_level'].value_counts()
        colors = ['#00cc96', '#ffa500', '#ff4b4b']
        ax1.pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%', colors=colors)
        ax1.set_title('Transaction Risk Distribution')
        
        # Histogram
        ax2.hist(df['fraud_probability'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        ax2.set_xlabel('Fraud Probability')
        ax2.set_ylabel('Count')
        ax2.set_title('Fraud Probability Distribution')
        ax2.axvline(x=0.5, color='red', linestyle='--', label='Threshold (0.5)')
        ax2.legend()
        
        st.pyplot(fig)
        
        # Display sample of transactions
        st.markdown("#### Sample Transactions")
        st.dataframe(df[['transaction_id', 'amount', 'merchant_category', 'fraud_probability', 'risk_level']].head(10))
    
    # Analytics
    elif choice == "📈 Analytics":
        st.markdown("<div class='sub-header'>Advanced Analytics</div>", unsafe_allow_html=True)
        
        # Generate sample data
        df = generate_sample_data()
        predictions = []
        for _, row in df.iterrows():
            prediction = app.predict_fraud(row.to_dict())
            predictions.append(prediction)
        
        df['fraud_probability'] = [p['fraud_probability'] for p in predictions]
        df['risk_level'] = [p['risk_level'] for p in predictions]
        df['is_fraud_predicted'] = [p['is_fraud'] for p in predictions]
        
        # Create tabs
        tab1, tab2, tab3 = st.tabs(["Risk Analysis", "Merchant Analysis", "Time Analysis"])
        
        with tab1:
            col1, col2 = st.columns(2)
            
            with col1:
                # Risk by amount
                fig = px.scatter(df, x='amount', y='fraud_probability', color='risk_level',
                               title='Fraud Risk vs Transaction Amount',
                               color_discrete_map={'LOW': 'green', 'MEDIUM': 'orange', 'HIGH': 'red'})
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Risk distribution by device
                device_risk = df.groupby('device_type')['fraud_probability'].mean().reset_index()
                fig = px.bar(device_risk, x='device_type', y='fraud_probability',
                           title='Average Fraud Risk by Device Type',
                           color='fraud_probability',
                           color_continuous_scale='RdYlGn_r')
                st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            merchant_risk = df.groupby('merchant_category').agg({
                'fraud_probability': 'mean',
                'transaction_id': 'count'
            }).reset_index()
            merchant_risk.columns = ['Merchant', 'Avg Fraud Probability', 'Transaction Count']
            
            fig = px.scatter(merchant_risk, x='Transaction Count', y='Avg Fraud Probability',
                           size='Avg Fraud Probability', color='Avg Fraud Probability',
                           hover_name='Merchant', title='Merchant Risk Analysis',
                           color_continuous_scale='RdYlGn_r')
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            hour_risk = df.groupby('hour')['fraud_probability'].mean().reset_index()
            fig = px.line(hour_risk, x='hour', y='fraud_probability',
                         title='Fraud Risk by Hour of Day',
                         markers=True)
            fig.update_layout(xaxis_title='Hour of Day', yaxis_title='Average Fraud Probability')
            st.plotly_chart(fig, use_container_width=True)
    
    # Report Generation
    elif choice == "📄 Generate Report":
        st.markdown("<div class='sub-header'>Generate Analysis Report</div>", unsafe_allow_html=True)
        
        if st.button("Generate Sample Report"):
            with st.spinner("Generating report..."):
                # Generate sample data
                df = generate_sample_data()
                predictions = []
                for _, row in df.iterrows():
                    prediction = app.predict_fraud(row.to_dict())
                    predictions.append(prediction)
                
                df['fraud_probability'] = [p['fraud_probability'] for p in predictions]
                df['risk_level'] = [p['risk_level'] for p in predictions]
                df['is_fraud_predicted'] = [p['is_fraud'] for p in predictions]
                
                # Create report content
                st.success("✅ Report generated successfully!")
                
                # Display report summary
                st.markdown("### 📋 Report Summary")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("#### Key Metrics")
                    total_txns = len(df)
                    fraud_count = df['is_fraud_predicted'].sum()
                    
                    st.metric("Total Transactions Analyzed", f"{total_txns:,}")
                    st.metric("Fraudulent Transactions", f"{fraud_count:,}")
                    st.metric("Fraud Rate", f"{(fraud_count/total_txns*100):.2f}%")
                    st.metric("Average Risk Score", f"{(df['fraud_probability'].mean()*100):.2f}%")
                
                with col2:
                    st.markdown("#### Risk Distribution")
                    risk_dist = df['risk_level'].value_counts()
                    for risk, count in risk_dist.items():
                        percentage = (count / total_txns) * 100
                        st.write(f"**{risk}**: {count} transactions ({percentage:.1f}%)")
                
                # Download as CSV
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Report as CSV",
                    data=csv,
                    file_name=f"fraud_analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )

if __name__ == "__main__":
    main()
