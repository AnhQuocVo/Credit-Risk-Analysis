# Credit Risk Customer Segmentation Analysis
# End-to-End Machine Learning Pipeline

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import silhouette_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("=== Credit Risk Customer Segmentation Analysis ===")
print("Loading required libraries... ✓")

# ================================================================
# 1. DATA LOADING & PREPROCESSING
# ================================================================

def load_and_preprocess_data():
    """
    Load train and test datasets and perform initial preprocessing
    """
    print("\n1. DATA LOADING & PREPROCESSING")
    print("-" * 50)
    
    try:
        # Load data
        train_df = pd.read_excel('data/train-FIN_ANA_DATA.xls')
        test_df = pd.read_excel('data/test-FIN_ANA_DATA.xls')
        
        print(f"✓ Training data loaded: {train_df.shape}")
        print(f"✓ Test data loaded: {test_df.shape}")
        
        # Display basic info
        print(f"\nTraining data columns: {list(train_df.columns)}")
        print(f"Test data columns: {list(test_df.columns)}")
        
        return train_df, test_df
        
    except FileNotFoundError as e:
        print(f"❌ Error loading files: {e}")
        print("Please ensure 'train-FIN_ANA_DATA.xls' and 'test-FIN_ANA_DATA.xls' are in the current directory")
        return None, None

def clean_and_encode_data(train_df, test_df):
    """
    Clean data and encode categorical variables
    """
    if train_df is None or test_df is None:
        return None, None, None, None
        
    print("\n📊 Data Cleaning & Encoding")
    
    # Combine for consistent encoding
    all_data = pd.concat([train_df.drop('Default Status', axis=1, errors='ignore'), test_df], 
                        ignore_index=True)
    
    # Separate numeric and categorical columns
    numeric_cols = all_data.select_dtypes(include=[np.number]).columns.tolist()
    if 'ACC_NO' in numeric_cols:
        numeric_cols.remove('ACC_NO')  # Remove account number from numeric processing
    
    categorical_cols = all_data.select_dtypes(include=['object']).columns.tolist()
    
    print(f"Numeric columns: {numeric_cols}")
    print(f"Categorical columns: {categorical_cols}")
    
    # Handle missing values
    for col in numeric_cols:
        all_data[col] = all_data[col].fillna(all_data[col].median())
    
    for col in categorical_cols:
        all_data[col] = all_data[col].fillna(all_data[col].mode()[0] if len(all_data[col].mode()) > 0 else 'Unknown')
    
    # Encode categorical variables
    le_dict = {}
    for col in categorical_cols:
        le = LabelEncoder()
        all_data[col + '_encoded'] = le.fit_transform(all_data[col].astype(str))
        le_dict[col] = le
    
    # Create final feature set for clustering
    feature_cols = numeric_cols + [col + '_encoded' for col in categorical_cols]
    
    # Split back into train/test
    train_len = len(train_df)
    train_features = all_data[:train_len][feature_cols].copy()
    test_features = all_data[train_len:][feature_cols].copy()
    
    # Add target variable back to train
    if 'Default Status' in train_df.columns:
        train_features['Default Status'] = train_df['Default Status'].values
    
    print(f"✓ Final feature set: {len(feature_cols)} features")
    print(f"✓ Missing values handled")
    print(f"✓ Categorical variables encoded")
    
    return train_features, test_features, feature_cols, le_dict

# ================================================================
# 2. EXPLORATORY DATA ANALYSIS
# ================================================================

def perform_eda(train_df, feature_cols):
    """
    Comprehensive Exploratory Data Analysis
    """
    print("\n2. EXPLORATORY DATA ANALYSIS")
    print("-" * 50)
    
    # Basic statistics
    print("📈 Dataset Overview:")
    print(f"Training samples: {len(train_df)}")
    print(f"Features: {len(feature_cols)}")
    
    if 'Default Status' in train_df.columns:
        default_rate = train_df['Default Status'].mean()
        print(f"Overall Default Rate: {default_rate:.2%}")
    
    # Create subplots for visualizations
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Credit Risk Dataset - Exploratory Data Analysis', fontsize=16, fontweight='bold')
    
    # 1. Default distribution
    if 'Default Status' in train_df.columns:
        default_counts = train_df['Default Status'].value_counts()
        axes[0,0].pie(default_counts.values, labels=['No Default', 'Default'], 
                     autopct='%1.1f%%', startangle=90, colors=['lightgreen', 'lightcoral'])
        axes[0,0].set_title('Default Status Distribution')
    
    # 2. Correlation heatmap (numeric features only)
    numeric_features = train_df[feature_cols].select_dtypes(include=[np.number])
    if len(numeric_features.columns) > 1:
        corr_matrix = numeric_features.corr()
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', 
                   center=0, ax=axes[0,1], fmt='.2f')
        axes[0,1].set_title('Feature Correlation Matrix')
    
    # 3. Distribution of key numeric features
    if len(numeric_features.columns) > 0:
        key_feature = numeric_features.columns[0]  # First numeric feature
        axes[1,0].hist(train_df[key_feature].dropna(), bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        axes[1,0].set_title(f'Distribution of {key_feature}')
        axes[1,0].set_xlabel(key_feature)
        axes[1,0].set_ylabel('Frequency')
    
    # 4. Default rates by categorical variables
    categorical_encoded = [col for col in feature_cols if col.endswith('_encoded')]
    if categorical_encoded and 'Default Status' in train_df.columns:
        cat_col = categorical_encoded[0]  # First categorical feature
        default_by_cat = train_df.groupby(cat_col)['Default Status'].agg(['count', 'mean'])
        default_by_cat['mean'].plot(kind='bar', ax=axes[1,1], color='orange', alpha=0.7)
        axes[1,1].set_title(f'Default Rate by {cat_col}')
        axes[1,1].set_ylabel('Default Rate')
        axes[1,1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.show()
    
    # Summary statistics
    print("\n📊 Summary Statistics:")
    print(train_df[feature_cols].describe())

# ================================================================
# 3. CLUSTERING ANALYSIS
# ================================================================

def determine_optimal_clusters(X_scaled, max_clusters=10):
    """
    Use Elbow Method and Silhouette Score to find optimal clusters
    """
    print("\n3. CLUSTERING ANALYSIS")
    print("-" * 50)
    print("🔍 Determining optimal number of clusters...")
    
    inertias = []
    silhouette_scores = []
    K_range = range(2, max_clusters + 1)
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))
    
    # Plot results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Elbow Method
    ax1.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Number of Clusters (k)')
    ax1.set_ylabel('Inertia')
    ax1.set_title('Elbow Method for Optimal k')
    ax1.grid(True, alpha=0.3)
    
    # Silhouette Score
    ax2.plot(K_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('Number of Clusters (k)')
    ax2.set_ylabel('Silhouette Score')
    ax2.set_title('Silhouette Score vs Number of Clusters')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Find optimal k
    optimal_k = K_range[np.argmax(silhouette_scores)]
    print(f"✓ Optimal number of clusters: {optimal_k} (highest silhouette score: {max(silhouette_scores):.3f})")
    
    return optimal_k

def perform_clustering(X_scaled, optimal_k):
    """
    Perform K-Means clustering with optimal k
    """
    print(f"\n🎯 Performing K-Means clustering with k={optimal_k}...")
    
    # Fit K-Means
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    # Calculate metrics
    silhouette_avg = silhouette_score(X_scaled, cluster_labels)
    print(f"✓ Silhouette Score: {silhouette_avg:.3f}")
    print(f"✓ Cluster distribution: {np.bincount(cluster_labels)}")
    
    return cluster_labels, kmeans

def visualize_clusters(X_scaled, cluster_labels, optimal_k):
    """
    Visualize clusters using PCA and t-SNE
    """
    print("\n📊 Visualizing clusters...")
    
    # PCA for dimensionality reduction
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    # t-SNE (if dataset not too large)
    if len(X_scaled) <= 5000:
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        X_tsne = tsne.fit_transform(X_scaled)
    else:
        # Sample for t-SNE if dataset is large
        sample_idx = np.random.choice(len(X_scaled), 3000, replace=False)
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        X_tsne_sample = tsne.fit_transform(X_scaled[sample_idx])
        X_tsne = np.full((len(X_scaled), 2), np.nan)
        X_tsne[sample_idx] = X_tsne_sample
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # PCA plot
    scatter1 = ax1.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, 
                          cmap='tab10', alpha=0.6, s=50)
    ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    ax1.set_title('Clusters Visualization - PCA')
    plt.colorbar(scatter1, ax=ax1)
    
    # t-SNE plot
    if not np.isnan(X_tsne).all():
        scatter2 = ax2.scatter(X_tsne[:, 0], X_tsne[:, 1], c=cluster_labels, 
                              cmap='tab10', alpha=0.6, s=50)
        ax2.set_xlabel('t-SNE 1')
        ax2.set_ylabel('t-SNE 2')
        ax2.set_title('Clusters Visualization - t-SNE')
        plt.colorbar(scatter2, ax=ax2)
    
    plt.tight_layout()
    plt.show()
    
    return pca, X_pca

# ================================================================
# 4. CLUSTER PROFILING & ANALYSIS
# ================================================================

def profile_clusters(train_df, cluster_labels, feature_cols, le_dict):
    """
    Create detailed cluster profiles
    """
    print("\n4. CLUSTER PROFILING & ANALYSIS")
    print("-" * 50)
    
    # Add cluster labels to dataframe
    train_clustered = train_df.copy()
    train_clustered['Cluster'] = cluster_labels
    
    # Cluster summary statistics
    print("📊 Cluster Summary:")
    cluster_summary = []
    
    for cluster_id in sorted(train_clustered['Cluster'].unique()):
        cluster_data = train_clustered[train_clustered['Cluster'] == cluster_id]
        cluster_size = len(cluster_data)
        
        summary = {'Cluster': cluster_id, 'Size': cluster_size, 'Proportion': cluster_size/len(train_clustered)}
        
        # Add default rate if available
        if 'Default Status' in train_clustered.columns:
            default_rate = cluster_data['Default Status'].mean()
            summary['Default_Rate'] = default_rate
        
        # Add key feature means
        numeric_features = train_clustered[feature_cols].select_dtypes(include=[np.number]).columns
        for col in numeric_features[:5]:  # Top 5 numeric features
            summary[f'Avg_{col}'] = cluster_data[col].mean()
        
        cluster_summary.append(summary)
        
        print(f"\nCluster {cluster_id}:")
        print(f"  Size: {cluster_size} ({cluster_size/len(train_clustered):.1%})")
        if 'Default Status' in train_clustered.columns:
            print(f"  Default Rate: {default_rate:.1%}")
    
    # Convert to DataFrame for easier analysis
    cluster_summary_df = pd.DataFrame(cluster_summary)
    print("\n" + "="*60)
    print("CLUSTER SUMMARY TABLE")
    print("="*60)
    print(cluster_summary_df.round(3))
    
    return train_clustered, cluster_summary_df

def analyze_cluster_risk(train_clustered):
    """
    Analyze risk characteristics by cluster
    """
    if 'Default Status' not in train_clustered.columns:
        print("⚠️ Default Status not available for risk analysis")
        return
    
    print("\n🎯 RISK ANALYSIS BY CLUSTER")
    print("-" * 40)
    
    # Risk ranking
    cluster_risk = train_clustered.groupby('Cluster')['Default Status'].agg(['count', 'mean']).round(4)
    cluster_risk.columns = ['Count', 'Default_Rate']
    cluster_risk = cluster_risk.sort_values('Default_Rate', ascending=False)
    
    print("Clusters ranked by risk (highest to lowest default rate):")
    for idx, (cluster_id, row) in enumerate(cluster_risk.iterrows()):
        risk_level = "HIGH" if row['Default_Rate'] > 0.15 else "MEDIUM" if row['Default_Rate'] > 0.05 else "LOW"
        print(f"{idx+1}. Cluster {cluster_id}: {row['Default_Rate']:.1%} default rate ({row['Count']} customers) - {risk_level} RISK")
    
    # Visualize risk by cluster
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Default rates by cluster
    cluster_risk['Default_Rate'].plot(kind='bar', ax=ax1, color='orange', alpha=0.7)
    ax1.set_title('Default Rate by Cluster')
    ax1.set_ylabel('Default Rate')
    ax1.set_xlabel('Cluster')
    ax1.tick_params(axis='x', rotation=0)
    
    # Cluster sizes
    cluster_risk['Count'].plot(kind='bar', ax=ax2, color='skyblue', alpha=0.7)
    ax2.set_title('Cluster Sizes')
    ax2.set_ylabel('Number of Customers')
    ax2.set_xlabel('Cluster')
    ax2.tick_params(axis='x', rotation=0)
    
    plt.tight_layout()
    plt.show()
    
    return cluster_risk

# ================================================================
# 5. FEATURE IMPORTANCE ANALYSIS
# ================================================================

def analyze_feature_importance(train_df, feature_cols):
    """
    Analyze feature importance for default prediction
    """
    if 'Default Status' not in train_df.columns:
        print("⚠️ Default Status not available for feature importance analysis")
        return
    
    print("\n5. FEATURE IMPORTANCE ANALYSIS")
    print("-" * 50)
    
    # Prepare data
    X = train_df[feature_cols]
    y = train_df['Default Status']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest for feature importance
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_scaled, y_train)
    
    # Get feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("🎯 Top 10 Most Important Features for Default Prediction:")
    print(feature_importance.head(10))
    
    # Visualize feature importance
    plt.figure(figsize=(12, 8))
    top_features = feature_importance.head(10)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Feature Importance')
    plt.title('Top 10 Features for Default Prediction')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()
    
    # Model performance
    y_pred = rf.predict(X_test_scaled)
    print(f"\n📊 Random Forest Model Performance:")
    print(f"Test Accuracy: {rf.score(X_test_scaled, y_test):.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return feature_importance, rf

# ================================================================
# 6. PROFITABILITY ANALYSIS
# ================================================================

def profitability_analysis(cluster_summary_df, train_clustered):
    """
    Simulate profitability analysis by cluster
    """
    print("\n6. PROFITABILITY ANALYSIS")
    print("-" * 50)
    
    if 'Default_Rate' not in cluster_summary_df.columns:
        print("⚠️ Default rates not available for profitability analysis")
        return
    
    # Assumptions for profitability calculation
    assumptions = {
        'interest_rate': 0.12,  # 12% annual interest rate
        'loan_amount': 10000,   # Average loan amount
        'loss_given_default': 0.6  # 60% loss if default occurs
    }
    
    print("📊 Profitability Assumptions:")
    for key, value in assumptions.items():
        print(f"  {key}: {value}")
    
    # Calculate expected profit per cluster
    profit_analysis = cluster_summary_df.copy()
    
    profit_analysis['Interest_Income'] = assumptions['loan_amount'] * assumptions['interest_rate']
    profit_analysis['Expected_Loss'] = (profit_analysis['Default_Rate'] * 
                                       assumptions['loan_amount'] * 
                                       assumptions['loss_given_default'])
    profit_analysis['Expected_Profit'] = (profit_analysis['Interest_Income'] - 
                                         profit_analysis['Expected_Loss'])
    profit_analysis['Total_Expected_Profit'] = (profit_analysis['Expected_Profit'] * 
                                               profit_analysis['Size'])
    
    # Sort by expected profit
    profit_analysis = profit_analysis.sort_values('Expected_Profit', ascending=False)
    
    print("\n💰 PROFITABILITY BY CLUSTER:")
    print("="*80)
    print(f"{'Cluster':<8} {'Size':<8} {'Default%':<10} {'Exp. Profit':<12} {'Total Profit':<15} {'Risk Level':<10}")
    print("="*80)
    
    total_profit = 0
    for _, row in profit_analysis.iterrows():
        risk_level = "HIGH" if row['Default_Rate'] > 0.15 else "MEDIUM" if row['Default_Rate'] > 0.05 else "LOW"
        total_profit += row['Total_Expected_Profit']
        print(f"{row['Cluster']:<8} {row['Size']:<8} {row['Default_Rate']:<10.1%} "
              f"${row['Expected_Profit']:<11.0f} ${row['Total_Expected_Profit']:<14.0f} {risk_level:<10}")
    
    print("="*80)
    print(f"{'TOTAL':<37} ${total_profit:.0f}")
    
    # Visualize profitability
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Expected profit per customer by cluster
    ax1.bar(profit_analysis['Cluster'].astype(str), profit_analysis['Expected_Profit'], 
           color='green', alpha=0.7)
    ax1.set_title('Expected Profit per Customer by Cluster')
    ax1.set_ylabel('Expected Profit ($)')
    ax1.set_xlabel('Cluster')
    
    # Total expected profit by cluster
    ax2.bar(profit_analysis['Cluster'].astype(str), profit_analysis['Total_Expected_Profit'], 
           color='blue', alpha=0.7)
    ax2.set_title('Total Expected Profit by Cluster')
    ax2.set_ylabel('Total Expected Profit ($)')
    ax2.set_xlabel('Cluster')
    
    plt.tight_layout()
    plt.show()
    
    return profit_analysis

# ================================================================
# 7. MAIN EXECUTION PIPELINE
# ================================================================

def main():
    """
    Main execution pipeline
    """
    print("🚀 Starting Credit Risk Customer Segmentation Analysis...")
    
    # Load and preprocess data
    train_df, test_df = load_and_preprocess_data()
    if train_df is None:
        return
    
    train_features, test_features, feature_cols, le_dict = clean_and_encode_data(train_df, test_df)
    if train_features is None:
        return
    
    # Exploratory Data Analysis
    perform_eda(train_features, feature_cols)
    
    # Prepare data for clustering (exclude target variable)
    clustering_features = [col for col in feature_cols if col != 'Default Status']
    X_cluster = train_features[clustering_features]
    
    # Scale features for clustering
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)
    
    # Clustering Analysis
    optimal_k = determine_optimal_clusters(X_scaled)
    cluster_labels, kmeans_model = perform_clustering(X_scaled, optimal_k)
    pca, X_pca = visualize_clusters(X_scaled, cluster_labels, optimal_k)
    
    # Cluster Profiling
    train_clustered, cluster_summary_df = profile_clusters(train_features, cluster_labels, feature_cols, le_dict)
    cluster_risk = analyze_cluster_risk(train_clustered)
    
    # Feature Importance (if target available)
    if 'Default Status' in train_features.columns:
        feature_importance, rf_model = analyze_feature_importance(train_features, clustering_features)
    
    # Profitability Analysis
    profit_analysis = profitability_analysis(cluster_summary_df, train_clustered)
    
    # Final Recommendations
    print("\n" + "="*60)
    print("🎯 FINAL INSIGHTS & RECOMMENDATIONS")
    print("="*60)
    
    if cluster_risk is not None:
        highest_risk_cluster = cluster_risk.index[0]
        lowest_risk_cluster = cluster_risk.index[-1]
        
        print(f"✅ RISK INSIGHTS:")
        print(f"   • Highest Risk: Cluster {highest_risk_cluster} ({cluster_risk.loc[highest_risk_cluster, 'Default_Rate']:.1%} default rate)")
        print(f"   • Lowest Risk: Cluster {lowest_risk_cluster} ({cluster_risk.loc[lowest_risk_cluster, 'Default_Rate']:.1%} default rate)")
        
    if profit_analysis is not None:
        most_profitable_cluster = profit_analysis.iloc[0]['Cluster']
        print(f"   • Most Profitable: Cluster {most_profitable_cluster} (${profit_analysis.iloc[0]['Expected_Profit']:.0f} per customer)")
        
    print(f"\n✅ BUSINESS RECOMMENDATIONS:")
    print(f"   • Focus marketing efforts on low-risk, high-profit clusters")
    print(f"   • Adjust interest rates based on cluster risk profiles")
    print(f"   • Implement enhanced due diligence for high-risk clusters")
    print(f"   • Consider risk-based pricing strategies")
    
    # Predict clusters for test data
    if test_features is not None:
        print(f"\n📊 Applying model to test data...")
        test_scaled = scaler.transform(test_features[clustering_features])
        test_clusters = kmeans_model.predict(test_scaled)
        print(f"✓ Test data clustered: {len(test_features)} customers assigned to {len(np.unique(test_clusters))} clusters")
        print(f"Test cluster distribution: {np.bincount(test_clusters)}")
    
    print(f"\n🎉 Analysis Complete! Check the visualizations and results above.")
    
    return {
        'train_clustered': train_clustered,
        'cluster_summary': cluster_summary_df,
        'profit_analysis': profit_analysis,
        'scaler': scaler,
        'kmeans_model': kmeans_model,
        'feature_cols': clustering_features
    }

# ================================================================
# RUN THE ANALYSIS
# ================================================================

if __name__ == "__main__":
    results = main()