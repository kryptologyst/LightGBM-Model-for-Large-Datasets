"""
Interactive Streamlit Web Application for LightGBM Model Training and Evaluation
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sqlite3
import json
from datetime import datetime
import io
import base64
from typing import Dict, Any, Optional

# Import our custom modules
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from lightgbm_model import AdvancedLightGBMModel
from data_generator import AdvancedDataGenerator

# Page configuration
st.set_page_config(
    page_title="Advanced LightGBM Model Trainer",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.25rem;
        padding: 0.75rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.25rem;
        padding: 0.75rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

class LightGBMApp:
    """Main Streamlit application class for LightGBM model training."""
    
    def __init__(self):
        """Initialize the application."""
        self.initialize_session_state()
        
    def initialize_session_state(self):
        """Initialize session state variables."""
        if 'model' not in st.session_state:
            st.session_state.model = None
        if 'data' not in st.session_state:
            st.session_state.data = None
        if 'target' not in st.session_state:
            st.session_state.target = None
        if 'training_complete' not in st.session_state:
            st.session_state.training_complete = False
        if 'evaluation_results' not in st.session_state:
            st.session_state.evaluation_results = None
    
    def render_header(self):
        """Render the application header."""
        st.markdown('<h1 class="main-header">🚀 Advanced LightGBM Model Trainer</h1>', unsafe_allow_html=True)
        st.markdown("""
        <div style="text-align: center; margin-bottom: 2rem;">
            <p style="font-size: 1.2rem; color: #666;">
                Train, evaluate, and optimize LightGBM models with advanced features including 
                hyperparameter tuning, cross-validation, and comprehensive visualizations.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    def render_sidebar(self):
        """Render the sidebar with navigation and controls."""
        st.sidebar.title("🎛️ Control Panel")
        
        # Navigation
        page = st.sidebar.selectbox(
            "Navigate to:",
            ["🏠 Home", "📊 Data Generation", "🤖 Model Training", "📈 Evaluation", "💾 Model Management"]
        )
        
        st.sidebar.markdown("---")
        
        # Quick stats if data is loaded
        if st.session_state.data is not None:
            st.sidebar.markdown("### 📋 Dataset Info")
            st.sidebar.info(f"""
            **Samples:** {len(st.session_state.data):,}
            **Features:** {len(st.session_state.data.columns):,}
            **Target:** {st.session_state.target.name if st.session_state.target is not None else 'None'}
            """)
        
        # Model status
        if st.session_state.model is not None:
            st.sidebar.markdown("### 🤖 Model Status")
            if st.session_state.training_complete:
                st.sidebar.success("✅ Model Trained")
            else:
                st.sidebar.warning("⏳ Model Loaded (Not Trained)")
        
        return page
    
    def render_home_page(self):
        """Render the home page."""
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            ### 🎯 Features
            - **Advanced Model Training** with Optuna hyperparameter optimization
            - **Cross-Validation** and comprehensive evaluation metrics
            - **Multiple Dataset Types** (Financial, E-commerce, Healthcare, IoT)
            - **Interactive Visualizations** with Plotly
            - **MLflow Integration** for experiment tracking
            """)
        
        with col2:
            st.markdown("""
            ### 🚀 Getting Started
            1. **Generate Data** - Create realistic datasets for training
            2. **Train Model** - Configure and train LightGBM with optimization
            3. **Evaluate** - Analyze performance with detailed metrics
            4. **Export** - Save models and results for production use
            """)
        
        with col3:
            st.markdown("""
            ### 📊 Supported Tasks
            - **Binary Classification** (Default prediction, Churn analysis)
            - **Multi-class Classification** (Category prediction)
            - **Regression** (Continuous value prediction)
            - **Anomaly Detection** (IoT sensor monitoring)
            """)
        
        # Quick start section
        st.markdown("---")
        st.markdown("### 🏃‍♂️ Quick Start")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🎲 Generate Sample Data", use_container_width=True):
                self.generate_sample_data()
        
        with col2:
            if st.button("📁 Load Existing Data", use_container_width=True):
                st.info("Use the Data Generation page to load from database or upload files.")
        
        with col3:
            if st.button("🤖 Train Quick Model", use_container_width=True):
                if st.session_state.data is not None:
                    self.train_quick_model()
                else:
                    st.error("Please generate or load data first!")
    
    def render_data_generation_page(self):
        """Render the data generation page."""
        st.markdown("## 📊 Data Generation & Loading")
        
        tab1, tab2, tab3 = st.tabs(["🎲 Generate New Data", "📁 Load from Database", "📤 Upload Data"])
        
        with tab1:
            self.render_data_generation_tab()
        
        with tab2:
            self.render_database_loading_tab()
        
        with tab3:
            self.render_file_upload_tab()
    
    def render_data_generation_tab(self):
        """Render the data generation tab."""
        st.markdown("### Generate Realistic Datasets")
        
        col1, col2 = st.columns(2)
        
        with col1:
            dataset_type = st.selectbox(
                "Dataset Type:",
                ["Financial (Credit Risk)", "E-commerce (Churn)", "Healthcare (Risk Assessment)", "IoT (Anomaly Detection)"]
            )
            
            n_samples = st.slider("Number of Samples:", 1000, 200000, 50000, step=1000)
            n_features = st.slider("Number of Features:", 10, 100, 30, step=5)
        
        with col2:
            st.markdown("#### Dataset Description")
            descriptions = {
                "Financial (Credit Risk)": "Realistic financial data with credit scores, income, debt ratios, and default risk prediction.",
                "E-commerce (Churn)": "Customer behavior data with purchase history, engagement metrics, and churn prediction.",
                "Healthcare (Risk Assessment)": "Medical data with vital signs, lab values, lifestyle factors, and health risk assessment.",
                "IoT (Anomaly Detection)": "Sensor data with temperature, humidity, vibration readings, and anomaly detection."
            }
            st.info(descriptions[dataset_type])
        
        if st.button("🎲 Generate Dataset", use_container_width=True):
            with st.spinner("Generating dataset..."):
                generator = AdvancedDataGenerator(random_state=42)
                
                if "Financial" in dataset_type:
                    data, target = generator.generate_financial_data(n_samples, n_features)
                elif "E-commerce" in dataset_type:
                    data, target = generator.generate_ecommerce_data(n_samples, n_features)
                elif "Healthcare" in dataset_type:
                    data, target = generator.generate_healthcare_data(n_samples, n_features)
                else:  # IoT
                    data, target = generator.generate_iot_sensor_data(n_samples, n_features)
                
                st.session_state.data = data
                st.session_state.target = target
                
                st.success(f"✅ Generated {len(data):,} samples with {len(data.columns)} features!")
                
                # Show preview
                st.markdown("#### Data Preview")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Features (first 5 rows):**")
                    st.dataframe(data.head())
                
                with col2:
                    st.markdown("**Target Distribution:**")
                    target_counts = target.value_counts()
                    fig = px.pie(values=target_counts.values, names=target_counts.index, 
                               title=f"Target: {target.name}")
                    st.plotly_chart(fig, use_container_width=True)
    
    def render_database_loading_tab(self):
        """Render the database loading tab."""
        st.markdown("### Load from SQLite Database")
        
        db_file = st.file_uploader("Upload SQLite Database:", type=['db', 'sqlite', 'sqlite3'])
        
        if db_file is not None:
            # Save uploaded file temporarily
            with open("temp_db.db", "wb") as f:
                f.write(db_file.read())
            
            try:
                conn = sqlite3.connect("temp_db.db")
                
                # Get available tables
                tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table';", conn)
                
                if len(tables) > 0:
                    selected_table = st.selectbox("Select Dataset:", tables['name'].tolist())
                    
                    if st.button("📁 Load Dataset"):
                        data = pd.read_sql_query(f"SELECT * FROM {selected_table}", conn)
                        
                        # Try to identify target column
                        target_cols = [col for col in data.columns if any(keyword in col.lower() 
                                     for keyword in ['target', 'label', 'risk', 'churn', 'anomaly', 'default'])]
                        
                        if target_cols:
                            target_col = st.selectbox("Select Target Column:", target_cols)
                            
                            st.session_state.target = data[target_col]
                            st.session_state.data = data.drop(columns=[target_col])
                            
                            st.success(f"✅ Loaded {len(data):,} samples!")
                        else:
                            st.warning("Could not automatically identify target column. Please specify manually.")
                
                conn.close()
                os.remove("temp_db.db")
                
            except Exception as e:
                st.error(f"Error loading database: {str(e)}")
    
    def render_file_upload_tab(self):
        """Render the file upload tab."""
        st.markdown("### Upload CSV/Excel File")
        
        uploaded_file = st.file_uploader("Choose a file:", type=['csv', 'xlsx', 'xls'])
        
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.csv'):
                    data = pd.read_csv(uploaded_file)
                else:
                    data = pd.read_excel(uploaded_file)
                
                st.markdown("#### File Preview")
                st.dataframe(data.head())
                
                # Target column selection
                target_col = st.selectbox("Select Target Column:", data.columns.tolist())
                
                if st.button("📁 Load Data"):
                    st.session_state.target = data[target_col]
                    st.session_state.data = data.drop(columns=[target_col])
                    
                    st.success(f"✅ Loaded {len(data):,} samples with {len(st.session_state.data.columns)} features!")
                    
            except Exception as e:
                st.error(f"Error loading file: {str(e)}")
    
    def render_model_training_page(self):
        """Render the model training page."""
        st.markdown("## 🤖 Model Training & Optimization")
        
        if st.session_state.data is None:
            st.warning("⚠️ Please generate or load data first!")
            return
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown("### ⚙️ Training Configuration")
            
            task_type = st.selectbox("Task Type:", ["binary", "multiclass", "regression"])
            
            use_optuna = st.checkbox("Use Optuna Optimization", value=True)
            
            if use_optuna:
                n_trials = st.slider("Optimization Trials:", 10, 500, 100, step=10)
            else:
                n_trials = 0
            
            cv_folds = st.slider("Cross-Validation Folds:", 3, 10, 5)
            test_size = st.slider("Test Set Size:", 0.1, 0.4, 0.2, step=0.05)
            
            st.markdown("### 🎯 Advanced Options")
            
            early_stopping = st.slider("Early Stopping Rounds:", 10, 100, 50, step=10)
            random_state = st.number_input("Random State:", value=42, step=1)
        
        with col2:
            st.markdown("### 📊 Dataset Overview")
            
            # Dataset statistics
            col2_1, col2_2, col2_3 = st.columns(3)
            
            with col2_1:
                st.metric("Samples", f"{len(st.session_state.data):,}")
            
            with col2_2:
                st.metric("Features", len(st.session_state.data.columns))
            
            with col2_3:
                if st.session_state.target is not None:
                    unique_targets = st.session_state.target.nunique()
                    st.metric("Target Classes", unique_targets)
            
            # Feature correlation heatmap
            if len(st.session_state.data.columns) <= 20:
                st.markdown("#### Feature Correlation Matrix")
                corr_matrix = st.session_state.data.corr()
                fig = px.imshow(corr_matrix, aspect="auto", color_continuous_scale="RdBu_r")
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
        
        # Training button
        st.markdown("---")
        
        if st.button("🚀 Start Training", use_container_width=True):
            self.train_model(task_type, use_optuna, n_trials, cv_folds, test_size, random_state)
    
    def render_evaluation_page(self):
        """Render the model evaluation page."""
        st.markdown("## 📈 Model Evaluation & Analysis")
        
        if not st.session_state.training_complete:
            st.warning("⚠️ Please train a model first!")
            return
        
        if st.session_state.evaluation_results is None:
            st.warning("⚠️ No evaluation results available!")
            return
        
        results = st.session_state.evaluation_results
        
        # Performance metrics
        st.markdown("### 🎯 Performance Metrics")
        
        if 'accuracy' in results:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Accuracy", f"{results['accuracy']:.4f}")
            
            with col2:
                st.metric("F1 Score", f"{results['f1_score']:.4f}")
            
            with col3:
                if 'roc_auc' in results:
                    st.metric("ROC AUC", f"{results['roc_auc']:.4f}")
            
            with col4:
                if st.session_state.model and st.session_state.model.cv_scores:
                    cv_score = st.session_state.model.cv_scores['mean_score']
                    st.metric("CV Score", f"{cv_score:.4f}")
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            if 'confusion_matrix' in results:
                st.markdown("#### Confusion Matrix")
                cm = results['confusion_matrix']
                fig = px.imshow(cm, text_auto=True, aspect="auto", 
                              color_continuous_scale="Blues")
                fig.update_layout(title="Confusion Matrix", height=400)
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            if st.session_state.model and st.session_state.model.feature_importance is not None:
                st.markdown("#### Feature Importance")
                fi = st.session_state.model.feature_importance.head(15)
                fig = px.bar(fi, x='importance', y='feature', orientation='h',
                           title="Top 15 Feature Importance")
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
        
        # Classification report
        if 'classification_report' in results:
            st.markdown("### 📊 Detailed Classification Report")
            st.text(results['classification_report'])
    
    def render_model_management_page(self):
        """Render the model management page."""
        st.markdown("## 💾 Model Management")
        
        if st.session_state.model is None:
            st.warning("⚠️ No model available!")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 💾 Save Model")
            
            model_name = st.text_input("Model Name:", value="lightgbm_model")
            
            if st.button("💾 Save Model"):
                try:
                    filepath = f"{model_name}.joblib"
                    st.session_state.model.save_model(filepath)
                    st.success(f"✅ Model saved as {filepath}")
                except Exception as e:
                    st.error(f"Error saving model: {str(e)}")
        
        with col2:
            st.markdown("### 📁 Load Model")
            
            uploaded_model = st.file_uploader("Upload Model File:", type=['joblib', 'pkl'])
            
            if uploaded_model is not None:
                try:
                    # Save uploaded file temporarily
                    with open("temp_model.joblib", "wb") as f:
                        f.write(uploaded_model.read())
                    
                    loaded_model = AdvancedLightGBMModel.load_model("temp_model.joblib")
                    st.session_state.model = loaded_model
                    
                    st.success("✅ Model loaded successfully!")
                    
                    os.remove("temp_model.joblib")
                    
                except Exception as e:
                    st.error(f"Error loading model: {str(e)}")
        
        # Model information
        if st.session_state.model is not None:
            st.markdown("---")
            st.markdown("### ℹ️ Model Information")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.info(f"**Task Type:** {st.session_state.model.task_type}")
            
            with col2:
                if st.session_state.model.best_params:
                    st.info(f"**Optimized:** Yes ({len(st.session_state.model.best_params)} params)")
                else:
                    st.info("**Optimized:** No")
            
            with col3:
                if st.session_state.training_complete:
                    st.info("**Status:** Trained")
                else:
                    st.info("**Status:** Loaded")
    
    def generate_sample_data(self):
        """Generate sample data for quick start."""
        with st.spinner("Generating sample data..."):
            generator = AdvancedDataGenerator(random_state=42)
            data, target = generator.generate_financial_data(10000, 25)
            
            st.session_state.data = data
            st.session_state.target = target
            
            st.success("✅ Sample financial dataset generated!")
    
    def train_quick_model(self):
        """Train a quick model with default parameters."""
        with st.spinner("Training quick model..."):
            from sklearn.model_selection import train_test_split
            
            X_train, X_test, y_train, y_test = train_test_split(
                st.session_state.data, st.session_state.target, 
                test_size=0.2, random_state=42
            )
            
            model = AdvancedLightGBMModel(task_type='binary', random_state=42)
            model.train(X_train.values, y_train.values, use_optuna=False)
            
            st.session_state.model = model
            st.session_state.training_complete = True
            
            # Quick evaluation
            results = model.evaluate(X_test.values, y_test.values)
            st.session_state.evaluation_results = results
            
            st.success("✅ Quick model trained successfully!")
    
    def train_model(self, task_type, use_optuna, n_trials, cv_folds, test_size, random_state):
        """Train the model with specified parameters."""
        with st.spinner("Training model... This may take a while."):
            from sklearn.model_selection import train_test_split
            
            # Progress tracking
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                # Split data
                status_text.text("Splitting data...")
                progress_bar.progress(10)
                
                X_train, X_test, y_train, y_test = train_test_split(
                    st.session_state.data, st.session_state.target,
                    test_size=test_size, random_state=random_state, 
                    stratify=st.session_state.target if task_type != 'regression' else None
                )
                
                # Initialize model
                status_text.text("Initializing model...")
                progress_bar.progress(20)
                
                model = AdvancedLightGBMModel(task_type=task_type, random_state=random_state)
                
                # Train model
                status_text.text("Training model...")
                progress_bar.progress(30)
                
                model.train(
                    X_train.values, y_train.values,
                    X_test.values, y_test.values,
                    use_optuna=use_optuna,
                    n_trials=n_trials
                )
                
                progress_bar.progress(70)
                
                # Cross-validation
                status_text.text("Performing cross-validation...")
                model.cross_validate(st.session_state.data.values, st.session_state.target.values, cv_folds)
                
                progress_bar.progress(85)
                
                # Evaluation
                status_text.text("Evaluating model...")
                results = model.evaluate(X_test.values, y_test.values)
                
                progress_bar.progress(100)
                status_text.text("Training completed!")
                
                # Store results
                st.session_state.model = model
                st.session_state.training_complete = True
                st.session_state.evaluation_results = results
                
                st.success("✅ Model training completed successfully!")
                
                # Show quick results
                if 'accuracy' in results:
                    st.info(f"🎯 **Accuracy:** {results['accuracy']:.4f}")
                if 'roc_auc' in results:
                    st.info(f"📊 **ROC AUC:** {results['roc_auc']:.4f}")
                
            except Exception as e:
                st.error(f"❌ Training failed: {str(e)}")
                progress_bar.progress(0)
                status_text.text("Training failed!")
    
    def run(self):
        """Run the Streamlit application."""
        self.render_header()
        page = self.render_sidebar()
        
        # Route to appropriate page
        if page == "🏠 Home":
            self.render_home_page()
        elif page == "📊 Data Generation":
            self.render_data_generation_page()
        elif page == "🤖 Model Training":
            self.render_model_training_page()
        elif page == "📈 Evaluation":
            self.render_evaluation_page()
        elif page == "💾 Model Management":
            self.render_model_management_page()

def main():
    """Main function to run the Streamlit app."""
    app = LightGBMApp()
    app.run()

if __name__ == "__main__":
    main()
