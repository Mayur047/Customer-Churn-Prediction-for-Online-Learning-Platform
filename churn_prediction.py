import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
import os
warnings.filterwarnings('ignore')

class ChurnPredictor:
    def __init__(self, output_dir=None):
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_importance = {}
        
        # Set output directory
        if output_dir is None:
            self.output_dir = r"C:\Users\ankit\OneDrive\Desktop\churn-prediction\results"
        else:
            self.output_dir = output_dir
            
        # Create output directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)
        print(f"Output directory set to: {self.output_dir}")
        
    def load_and_preprocess_data(self, file_path):
        """Load and preprocess the dataset"""
        print("Loading and preprocessing data...")
        
        # Load data
        self.df = pd.read_csv(file_path)
        print(f"Dataset shape: {self.df.shape}")
        print(f"Missing values:\n{self.df.isnull().sum()}")
        
        # Handle missing values
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        
        # Fill numeric missing values with median
        for col in numeric_cols:
            if self.df[col].isnull().sum() > 0:
                self.df[col].fillna(self.df[col].median(), inplace=True)
        
        # Fill categorical missing values with mode
        for col in categorical_cols:
            if col != 'churn' and self.df[col].isnull().sum() > 0:
                self.df[col].fillna(self.df[col].mode()[0], inplace=True)
        
        # Encode categorical variables
        le = LabelEncoder()
        for col in categorical_cols:
            if col != 'churn':
                self.df[col] = le.fit_transform(self.df[col].astype(str))
        
        # Prepare features and target
        self.X = self.df.drop('churn', axis=1)
        self.y = self.df['churn']
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print("Data preprocessing completed!")
        return self.df
    
    def exploratory_data_analysis(self):
        """Perform EDA and create visualizations"""
        print("\nPerforming Exploratory Data Analysis...")
        
        # Set up the plotting style
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Churn distribution
        churn_counts = self.df['churn'].value_counts()
        axes[0, 0].pie(churn_counts.values, labels=['Retained', 'Churned'], autopct='%1.1f%%')
        axes[0, 0].set_title('Churn Distribution')
        
        # Correlation heatmap
        corr_matrix = self.df.corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[0, 1])
        axes[0, 1].set_title('Feature Correlation Matrix')
        
        # Feature distributions for top features
        numeric_features = self.X.select_dtypes(include=[np.number]).columns[:6]
        
        # Box plots for numeric features
        for i, feature in enumerate(numeric_features[:2]):
            if i < 2:
                row, col = 1, i
                self.df.boxplot(column=feature, by='churn', ax=axes[row, col])
                axes[row, col].set_title(f'{feature} by Churn Status')
                axes[row, col].set_xlabel('Churn')
        
        plt.tight_layout()
        # Save to output directory
        eda_path = os.path.join(self.output_dir, 'eda_analysis.png')
        plt.savefig(eda_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"EDA analysis saved to: {eda_path}")
        
        # Print summary statistics
        print("\nDataset Summary:")
        print(f"Total customers: {len(self.df)}")
        print(f"Churned customers: {self.df['churn'].sum()} ({self.df['churn'].mean()*100:.1f}%)")
        print(f"Retained customers: {len(self.df) - self.df['churn'].sum()} ({(1-self.df['churn'].mean())*100:.1f}%)")
    
    def train_models(self):
        """Train multiple classification models"""
        print("\nTraining models...")
        
        # Define models
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42)
        }
        
        # Train and evaluate models
        results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Use scaled data for Logistic Regression, original for tree-based models
            if name == 'Logistic Regression':
                X_train_use = self.X_train_scaled
                X_test_use = self.X_test_scaled
            else:
                X_train_use = self.X_train
                X_test_use = self.X_test
            
            # Train model
            model.fit(X_train_use, self.y_train)
            
            # Predictions
            y_pred = model.predict(X_test_use)
            y_pred_proba = model.predict_proba(X_test_use)[:, 1]
            
            # Metrics
            auc_score = roc_auc_score(self.y_test, y_pred_proba)
            cv_scores = cross_val_score(model, X_train_use, self.y_train, cv=5, scoring='roc_auc')
            
            results[name] = {
                'model': model,
                'auc_score': auc_score,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"{name} - AUC: {auc_score:.3f}, CV AUC: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")
        
        self.models = results
        return results
    
    def feature_importance_analysis(self):
        """Analyze feature importance and generate retention strategies"""
        print("\nAnalyzing feature importance...")
        
        # Get feature importance from tree-based models
        rf_model = self.models['Random Forest']['model']
        gb_model = self.models['Gradient Boosting']['model']
        
        # Feature importance from Random Forest
        rf_importance = pd.DataFrame({
            'feature': self.X.columns,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Feature importance from Gradient Boosting
        gb_importance = pd.DataFrame({
            'feature': self.X.columns,
            'importance': gb_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Logistic Regression coefficients
        lr_model = self.models['Logistic Regression']['model']
        lr_coef = pd.DataFrame({
            'feature': self.X.columns,
            'coefficient': np.abs(lr_model.coef_[0])
        }).sort_values('coefficient', ascending=False)
        
        # Plot feature importance
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Random Forest
        rf_importance.head(10).plot(x='feature', y='importance', kind='barh', ax=axes[0])
        axes[0].set_title('Random Forest Feature Importance')
        axes[0].set_xlabel('Importance')
        
        # Gradient Boosting
        gb_importance.head(10).plot(x='feature', y='importance', kind='barh', ax=axes[1])
        axes[1].set_title('Gradient Boosting Feature Importance')
        axes[1].set_xlabel('Importance')
        
        # Logistic Regression
        lr_coef.head(10).plot(x='feature', y='coefficient', kind='barh', ax=axes[2])
        axes[2].set_title('Logistic Regression Feature Importance')
        axes[2].set_xlabel('|Coefficient|')
        
        plt.tight_layout()
        # Save to output directory
        feature_imp_path = os.path.join(self.output_dir, 'feature_importance.png')
        plt.savefig(feature_imp_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"Feature importance plot saved to: {feature_imp_path}")
        
        # Store feature importance
        self.feature_importance = {
            'random_forest': rf_importance,
            'gradient_boosting': gb_importance,
            'logistic_regression': lr_coef
        }
        
        return self.feature_importance
    
    def generate_retention_strategies(self):
        """Generate personalized retention strategies based on feature importance"""
        print("\nGenerating Retention Strategies...")
        
        # Get top features from Random Forest (generally most reliable for feature importance)
        top_features = self.feature_importance['random_forest'].head(10)
        
        # Define retention strategies based on common online learning platform features
        strategies = {
            'course_completion_rate': [
                "Implement adaptive learning paths to match user pace",
                "Provide micro-learning modules for busy users",
                "Offer completion incentives and certificates"
            ],
            'days_since_last_login': [
                "Send personalized re-engagement emails",
                "Implement push notifications for inactive users",
                "Offer special comeback discounts"
            ],
            'total_time_spent': [
                "Gamify the learning experience with progress tracking",
                "Provide time-based achievements and milestones",
                "Recommend optimal study schedules"
            ],
            'support_tickets': [
                "Improve onboarding and tutorial quality",
                "Implement proactive support outreach",
                "Create comprehensive FAQ and help center"
            ],
            'subscription_length': [
                "Offer loyalty rewards for long-term subscribers",
                "Provide early renewal discounts",
                "Create exclusive content for premium members"
            ],
            'age': [
                "Design age-appropriate learning interfaces",
                "Offer mentorship programs",
                "Create peer learning communities"
            ],
            'payment_method': [
                "Offer flexible payment options",
                "Implement payment failure recovery flows",
                "Provide payment reminders and assistance"
            ]
        }
        
        print("\n" + "="*60)
        print("PERSONALIZED RETENTION STRATEGIES")
        print("="*60)
        
        retention_report = []
        
        for idx, row in top_features.iterrows():
            feature = row['feature']
            importance = row['importance']
            
            print(f"\n{idx+1}. {feature.upper()} (Importance: {importance:.3f})")
            print("-" * 50)
            
            # Get strategies for this feature or provide generic ones
            feature_strategies = strategies.get(feature, [
                f"Monitor and optimize {feature} through A/B testing",
                f"Provide personalized recommendations based on {feature}",
                f"Implement targeted interventions for users with concerning {feature} patterns"
            ])
            
            for i, strategy in enumerate(feature_strategies, 1):
                print(f"   {i}. {strategy}")
                retention_report.append({
                    'feature': feature,
                    'importance': importance,
                    'strategy': strategy
                })
        
        # Save retention strategies to DataFrame
        self.retention_strategies = pd.DataFrame(retention_report)
        
        return self.retention_strategies
    
    def model_evaluation_report(self):
        """Generate comprehensive model evaluation report"""
        print("\n" + "="*60)
        print("MODEL EVALUATION REPORT")
        print("="*60)
        
        # Create comparison plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # ROC Curves
        for name, results in self.models.items():
            fpr, tpr, _ = roc_curve(self.y_test, results['probabilities'])
            axes[0, 0].plot(fpr, tpr, label=f"{name} (AUC = {results['auc_score']:.3f})")
        
        axes[0, 0].plot([0, 1], [0, 1], 'k--')
        axes[0, 0].set_xlabel('False Positive Rate')
        axes[0, 0].set_ylabel('True Positive Rate')
        axes[0, 0].set_title('ROC Curves Comparison')
        axes[0, 0].legend()
        
        # Model Performance Comparison
        model_names = list(self.models.keys())
        auc_scores = [self.models[name]['auc_score'] for name in model_names]
        cv_means = [self.models[name]['cv_mean'] for name in model_names]
        
        x = np.arange(len(model_names))
        width = 0.35
        
        axes[0, 1].bar(x - width/2, auc_scores, width, label='Test AUC', alpha=0.8)
        axes[0, 1].bar(x + width/2, cv_means, width, label='CV AUC', alpha=0.8)
        axes[0, 1].set_xlabel('Models')
        axes[0, 1].set_ylabel('AUC Score')
        axes[0, 1].set_title('Model Performance Comparison')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(model_names, rotation=45)
        axes[0, 1].legend()
        
        # Confusion Matrix for best model
        best_model_name = max(self.models.keys(), key=lambda x: self.models[x]['auc_score'])
        best_predictions = self.models[best_model_name]['predictions']
        
        cm = confusion_matrix(self.y_test, best_predictions)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0])
        axes[1, 0].set_title(f'Confusion Matrix - {best_model_name}')
        axes[1, 0].set_xlabel('Predicted')
        axes[1, 0].set_ylabel('Actual')
        
        # Feature Importance (Top 10)
        top_features = self.feature_importance['random_forest'].head(10)
        axes[1, 1].barh(range(len(top_features)), top_features['importance'])
        axes[1, 1].set_yticks(range(len(top_features)))
        axes[1, 1].set_yticklabels(top_features['feature'])
        axes[1, 1].set_xlabel('Importance')
        axes[1, 1].set_title('Top 10 Features (Random Forest)')
        
        plt.tight_layout()
        # Save to output directory
        eval_report_path = os.path.join(self.output_dir, 'model_evaluation_report.png')
        plt.savefig(eval_report_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"Model evaluation report saved to: {eval_report_path}")
        
        # Print detailed classification report for best model
        print(f"\nDetailed Classification Report - {best_model_name}:")
        print(classification_report(self.y_test, best_predictions))
        
        return best_model_name
    
    def save_results(self):
        """Save all results to files"""
        print("\nSaving results...")
        
        # Save feature importance
        for model_name, importance_df in self.feature_importance.items():
            file_path = os.path.join(self.output_dir, f'feature_importance_{model_name}.csv')
            importance_df.to_csv(file_path, index=False)
            print(f"Feature importance ({model_name}) saved to: {file_path}")
        
        # Save retention strategies
        if hasattr(self, 'retention_strategies'):
            strategies_path = os.path.join(self.output_dir, 'retention_strategies.csv')
            self.retention_strategies.to_csv(strategies_path, index=False)
            print(f"Retention strategies saved to: {strategies_path}")
        
        # Save model performance summary
        performance_summary = pd.DataFrame({
            'Model': list(self.models.keys()),
            'AUC_Score': [self.models[name]['auc_score'] for name in self.models.keys()],
            'CV_Mean': [self.models[name]['cv_mean'] for name in self.models.keys()],
            'CV_Std': [self.models[name]['cv_std'] for name in self.models.keys()]
        })
        performance_path = os.path.join(self.output_dir, 'model_performance_summary.csv')
        performance_summary.to_csv(performance_path, index=False)
        print(f"Model performance summary saved to: {performance_path}")
        
        # Save processed dataset
        processed_data_path = os.path.join(self.output_dir, 'processed_dataset.csv')
        self.df.to_csv(processed_data_path, index=False)
        print(f"Processed dataset saved to: {processed_data_path}")
        
        print("All results saved successfully!")

def main():
    """Main execution function"""
    print("Customer Churn Prediction for Online Learning Platform")
    print("="*60)
    
    # Initialize predictor with custom output directory
    output_directory = r"C:\Users\ankit\OneDrive\Desktop\churn-prediction\results"
    predictor = ChurnPredictor(output_dir=output_directory)
    
    # Load and preprocess data
    df = predictor.load_and_preprocess_data(r"C:\Users\ankit\OneDrive\Desktop\churn-prediction\data\online_learning_churn_data.csv")
    
    # Perform EDA
    predictor.exploratory_data_analysis()
    
    # Train models
    results = predictor.train_models()
    
    # Analyze feature importance
    feature_importance = predictor.feature_importance_analysis()
    
    # Generate retention strategies
    retention_strategies = predictor.generate_retention_strategies()
    
    # Model evaluation report
    best_model = predictor.model_evaluation_report()
    
    # Save results
    predictor.save_results()
    
    print(f"\nProject completed successfully!")
    print(f"Best performing model: {best_model}")
    print(f"Best AUC Score: {predictor.models[best_model]['auc_score']:.3f}")
    print(f"All output files saved to: {output_directory}")

if __name__ == "__main__":
    main()