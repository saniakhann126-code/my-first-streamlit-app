import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import plotly.express as px
import plotly.graph_objects as go

# Set page layout and config
st.set_page_config(
    page_title="AdSales | Advertising ROI Optimizer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling
st.markdown("""
<style>
    /* CSS Styles for custom cards and widgets */
    .metric-card {
        background-color: #151b2c;
        border: 1px solid #232d4b;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        border-color: #6366f1;
    }
    .metric-val {
        font-size: 2.2rem;
        font-weight: 700;
        color: #6366f1;
        margin: 10px 0;
    }
    .metric-title {
        font-size: 0.9rem;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .main-title {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3rem;
        margin-bottom: 5px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- Load the Dataset -----------------
@st.cache_data
def load_data():
    try:
        # Load dataset from the workspace
        return pd.read_csv('dataset.csv')
    except Exception as e:
        st.error(f"Error loading dataset.csv: {e}")
        # Return fallback dummy data matching the original scale if file fails
        np.random.seed(42)
        n = 200
        tv = np.random.uniform(0.7, 296.4, n)
        radio = np.random.uniform(0.0, 49.6, n)
        newspaper = np.random.uniform(0.3, 114.0, n)
        sales = 2.9 + 0.045*tv + 0.18*radio + 0.001*newspaper - 0.0001*(tv**2) + np.random.normal(0, 1.2, n)
        return pd.DataFrame({'TV': tv, 'Radio': radio, 'Newspaper': newspaper, 'Sales': sales})

df = load_data()

# ----------------- Sidebar -----------------
st.sidebar.markdown("<h2 style='color: #6366f1; font-weight:700;'>⚙️ Optimization Settings</h2>", unsafe_allow_html=True)

# Model Settings Expander
with st.sidebar.expander("Model Configuration", expanded=True):
    poly_degree = st.slider("Polynomial Degree", min_value=1, max_value=5, value=2, step=1,
                            help="Degree of the polynomial features. Degree 2 captures diminishing returns.")
    test_size_pct = st.slider("Test Dataset Split (%)", min_value=10, max_value=50, value=20, step=5,
                              help="Percentage of the data to keep for testing model performance.")
    random_seed = st.number_input("Random Seed", min_value=1, max_value=1000, value=42, step=1,
                                 help="Seed for reproducible train-test splits.")

# ----------------- Train Polynomial Regression Model -----------------
@st.cache_resource
def train_model(data, degree, test_pct, seed):
    X = data[['TV', 'Radio', 'Newspaper']]
    y = data['Sales']
    
    # Train-test split
    test_size = test_pct / 100.0
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)
    
    # Fit Polynomial Features
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)
    
    # Fit Linear Regression Model
    model = LinearRegression()
    model.fit(X_train_poly, y_train)
    
    # Model evaluation
    y_pred = model.predict(X_test_poly)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    return model, poly, rmse, r2, mae, X_train, X_test, y_train, y_test, y_pred

# Perform model training
model, poly, rmse, r2, mae, X_train, X_test, y_train, y_test, y_pred = train_model(
    df, poly_degree, test_size_pct, random_seed
)

# Sales Predictor Sidebar Input
st.sidebar.markdown("<hr style='border-color: #232d4b;'>", unsafe_allow_html=True)
st.sidebar.markdown("<h2 style='color: #a855f7; font-weight:700;'>💰 Ad Budget Simulator</h2>", unsafe_allow_html=True)

# Dynamic bounds based on actual data
tv_min, tv_max = float(df['TV'].min()), float(df['TV'].max())
radio_min, radio_max = float(df['Radio'].min()), float(df['Radio'].max())
newsp_min, newsp_max = float(df['Newspaper'].min()), float(df['Newspaper'].max())

tv_input = st.sidebar.slider("TV Advertising Budget ($k)", min_value=0.0, max_value=float(np.ceil(tv_max)), value=float(round(df['TV'].mean(), 1)))
radio_input = st.sidebar.slider("Radio Advertising Budget ($k)", min_value=0.0, max_value=float(np.ceil(radio_max)), value=float(round(df['Radio'].mean(), 1)))
newsp_input = st.sidebar.slider("Newspaper Advertising Budget ($k)", min_value=0.0, max_value=float(np.ceil(newsp_max)), value=float(round(df['Newspaper'].mean(), 1)))

# Real-time Sales Prediction
input_df = pd.DataFrame([[tv_input, radio_input, newsp_input]], columns=['TV', 'Radio', 'Newspaper'])
input_poly = poly.transform(input_df)
predicted_sales = model.predict(input_poly)[0]

# Sidebar Predictor Output
st.sidebar.markdown("<hr style='border-color: #232d4b;'>", unsafe_allow_html=True)
st.sidebar.markdown(f"""
    <div class="metric-card" style="margin-top: 10px;">
        <div class="metric-title">💡 Forecasted Sales</div>
        <div class="metric-val">${predicted_sales:.2f}M</div>
        <div style="font-size:0.8rem; color:#9ca3af;">
            For dynamic ad budget configuration
        </div>
    </div>
""", unsafe_allow_html=True)

# ----------------- Main Dashboard UI -----------------

# Header
st.markdown("<h1 class='main-title'>Advertising Sales ROI Optimizer</h1>", unsafe_allow_html=True)
st.markdown("<p style='color: #9ca3af; font-size:1.15rem; margin-bottom: 25px;'>Optimizing product sales through Polynomial Regression and dynamic budget allocation simulator.</p>", unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3 = st.tabs([
    "📊 Dataset Exploration", 
    "📈 Model Optimization & Evaluation", 
    "🔄 Diminishing Returns Analysis"
])

# ----------------- Tab 1: Dataset Exploration -----------------
with tab1:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Dataset Summary & Sample")
        st.write("Below is a sample of the historical marketing data, describing advertising spending on TV, Radio, and Newspaper channels alongside resulting Sales (all figures in thousands/millions of dollars).")
        st.dataframe(df, height=300, use_container_width=True)
        
        # Descriptives in expandable
        with st.expander("Show Statistical Breakdown"):
            st.dataframe(df.describe().T, use_container_width=True)
            
    with col2:
        st.subheader("Channel Correlations")
        st.write("Understand the linear relationships between channels and sales. Strong correlation suggests primary impact drivers.")
        corr_matrix = df.corr()
        fig_corr = px.imshow(
            corr_matrix, 
            text_auto=True, 
            color_continuous_scale="Purples",
            aspect="auto"
        )
        fig_corr.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color="#f3f4f6"),
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown("<hr style='border-color: #232d4b;'>", unsafe_allow_html=True)
    st.subheader("3D Marketing Mix Visualizer")
    st.write("Rotate and zoom to explore how TV and Radio spending interact to boost Sales. The color scale highlights the Newspaper budget.")
    
    fig_3d = px.scatter_3d(
        df, x='TV', y='Radio', z='Sales',
        color='Newspaper',
        color_continuous_scale='Viridis',
        labels={'TV': 'TV Ad Spend', 'Radio': 'Radio Ad Spend', 'Sales': 'Sales'},
        opacity=0.8,
        height=600
    )
    fig_3d.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        scene=dict(
            xaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="gray", showbackground=False),
            yaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="gray", showbackground=False),
            zaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="gray", showbackground=False)
        ),
        font=dict(color="#f3f4f6"),
        margin=dict(l=0, r=0, t=10, b=0)
    )
    st.plotly_chart(fig_3d, use_container_width=True)

# ----------------- Tab 2: Model Optimization & Evaluation -----------------
with tab2:
    st.subheader("Polynomial Regression Performance")
    st.write(f"The model is currently fitted with a **Degree = {poly_degree}** polynomial mapping. Training is computed dynamically from sidebar parameterizations.")
    
    # Metric cards layout
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">R-squared (R² Score)</div>
                <div class="metric-val">{r2:.4f}</div>
                <div style="font-size:0.8rem; color:#10b981;">
                    Explains {r2*100:.1f}% of Sales variance
                </div>
            </div>
        """, unsafe_allow_html=True)
        
    with m_col2:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Root Mean Squared Error (RMSE)</div>
                <div class="metric-val">{rmse:.4f}</div>
                <div style="font-size:0.8rem; color:#9ca3af;">
                    Standard deviation of residuals
                </div>
            </div>
        """, unsafe_allow_html=True)
        
    with m_col3:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Mean Absolute Error (MAE)</div>
                <div class="metric-val">{mae:.4f}</div>
                <div style="font-size:0.8rem; color:#9ca3af;">
                    Average absolute prediction error
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br><hr style='border-color: #232d4b;'><br>", unsafe_allow_html=True)
    
    col_eval1, col_eval2 = st.columns(2)
    
    with col_eval1:
        st.subheader("Actual vs. Predicted Sales")
        st.write("A diagonal identity line shows perfect predictions. Points closer to the line represent highly accurate forecasts.")
        
        # Plotly Actual vs Pred
        fig_eval = go.Figure()
        fig_eval.add_trace(go.Scatter(
            x=y_test, y=y_pred,
            mode='markers',
            marker=dict(color='#8b5cf6', size=8, opacity=0.8),
            name='Test Data Predictions'
        ))
        # Perfect diagonal line
        diag_line = np.linspace(min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max()), 100)
        fig_eval.add_trace(go.Scatter(
            x=diag_line, y=diag_line,
            mode='lines',
            line=dict(color='#ef4444', width=2, dash='dash'),
            name='Ideal Line (y = x)'
        ))
        fig_eval.update_layout(
            xaxis_title="Actual Sales",
            yaxis_title="Predicted Sales",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color="#f3f4f6"),
            legend=dict(x=0.02, y=0.98),
            xaxis=dict(gridcolor="#1e293b"),
            yaxis=dict(gridcolor="#1e293b"),
            margin=dict(l=40, r=40, t=30, b=40)
        )
        st.plotly_chart(fig_eval, use_container_width=True)
        
    with col_eval2:
        st.subheader("Residual Plot Analysis")
        st.write("Plotting residuals (errors) vs predicted values. A random scattering of points around the zero line indicates a good fit.")
        
        residuals = y_test - y_pred
        fig_res = go.Figure()
        fig_res.add_trace(go.Scatter(
            x=y_pred, y=residuals,
            mode='markers',
            marker=dict(color='#06b6d4', size=8, opacity=0.8),
            name='Residuals'
        ))
        fig_res.add_hline(y=0, line_dash="dash", line_color="#ef4444", line_width=2)
        fig_res.update_layout(
            xaxis_title="Predicted Sales",
            yaxis_title="Residual (Actual - Predicted)",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color="#f3f4f6"),
            xaxis=dict(gridcolor="#1e293b"),
            yaxis=dict(gridcolor="#1e293b"),
            margin=dict(l=40, r=40, t=30, b=40)
        )
        st.plotly_chart(fig_res, use_container_width=True)

# ----------------- Tab 3: Diminishing Returns Analysis -----------------
with tab3:
    st.subheader("Isolating Diminishing Returns")
    st.write("Polynomial regression of degree 2 or higher allows us to model non-linear curves. This reveals at what budget levels additional marketing spending starts to yield diminishing returns.")
    
    # Feature selector for isolating effects
    selected_feature = st.selectbox(
        "Select Ad Channel to Analyze:",
        options=["TV", "Radio", "Newspaper"],
        index=0,
        help="Plot the isolated effect of this channel on Sales, holding other channel budgets constant."
    )
    
    # Configuration inputs for fixing other features
    other_features = [col for col in ["TV", "Radio", "Newspaper"] if col != selected_feature]
    
    col_feat1, col_feat2 = st.columns(2)
    with col_feat1:
        fixed_val1 = st.slider(
            f"Fix {other_features[0]} Budget ($k):",
            min_value=0.0,
            max_value=float(np.ceil(df[other_features[0]].max())),
            value=float(round(df[other_features[0]].median(), 1)),
            help=f"Set constant budget value for {other_features[0]}"
        )
    with col_feat2:
        fixed_val2 = st.slider(
            f"Fix {other_features[1]} Budget ($k):",
            min_value=0.0,
            max_value=float(np.ceil(df[other_features[1]].max())),
            value=float(round(df[other_features[1]].median(), 1)),
            help=f"Set constant budget value for {other_features[1]}"
        )

    # Generate range and predictions
    feat_min = df[selected_feature].min()
    feat_max = df[selected_feature].max()
    feat_range = np.linspace(feat_min, feat_max, 200)
    
    # Build dataframe for prediction
    dummy_data = pd.DataFrame(index=range(200))
    dummy_data[selected_feature] = feat_range
    dummy_data[other_features[0]] = fixed_val1
    dummy_data[other_features[1]] = fixed_val2
    
    # Rearrange columns to match training set sequence: 'TV', 'Radio', 'Newspaper'
    dummy_data = dummy_data[['TV', 'Radio', 'Newspaper']]
    
    # Transform and predict
    dummy_poly = poly.transform(dummy_data)
    pred_curve = model.predict(dummy_poly)
    
    # Plotly visualization
    fig_curve = go.Figure()
    
    # Actual scatter points
    fig_curve.add_trace(go.Scatter(
        x=df[selected_feature], y=df['Sales'],
        mode='markers',
        marker=dict(color='gray', size=6, opacity=0.4),
        name='Actual Sales Data'
    ))
    
    # Regression Curve
    fig_curve.add_trace(go.Scatter(
        x=feat_range, y=pred_curve,
        mode='lines',
        line=dict(color='#10b981', width=4),
        name=f'Regression Curve (Degree {poly_degree})'
    ))
    
    fig_curve.update_layout(
        title=dict(
            text=f"{selected_feature} Budget vs Sales (Holding {other_features[0]} = ${fixed_val1}k, {other_features[1]} = ${fixed_val2}k)",
            font=dict(size=14, color="#f3f4f6")
        ),
        xaxis_title=f"{selected_feature} Advertising Budget ($k)",
        yaxis_title="Predicted Product Sales",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color="#f3f4f6"),
        xaxis=dict(gridcolor="#1e293b"),
        yaxis=dict(gridcolor="#1e293b"),
        margin=dict(l=40, r=40, t=50, b=40)
    )
    st.plotly_chart(fig_curve, use_container_width=True)
    
    # Business insight callout box
    st.info(f"💡 **Strategy Insight:** Notice how the green curve bends as budget increases. When the slope flattens, it shows a **diminishing return** on your investment. If your polynomial degree is set to 2 or higher, the model captures this concave curve perfectly, guiding you to avoid over-allocating budget to any single advertising channel.")