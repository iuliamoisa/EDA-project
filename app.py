import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(
    page_title="EDA Books Dataset",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Exploratory Data Analysis")
st.sidebar.header("📂 Încărcare fișier")

uploaded_file = st.sidebar.file_uploader(
    "Încarcă fișier CSV",
    type=["csv"]
)

if uploaded_file is None:
    st.info("⬅️ Încarcă un fișier CSV din sidebar pentru a începe analiza.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("✅ Fișier încărcat cu succes!")
except Exception as e:
    st.error(f"Eroare la citirea fișierului: {e}")
    st.stop()

df.columns = df.columns.str.strip()

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
categorical_cols = df.select_dtypes(include="object").columns.tolist()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📥 CERINȚA 1 – Filtrare date",
    "📊 CERINȚA 2 – Overview",
    "📈 CERINȚA 3 – Numeric",
    "📚 CERINȚA 4 – Categoric",
    "🔗 CERINȚA 5 – Corelații & Outlieri"
])

with tab1:
    st.header("📥 CERINȚA 1 – Încărcare și filtrare date")

    st.subheader("Primele 10 rânduri")
    st.dataframe(df.head(10), use_container_width=True)

    df_filtered = df.copy()

    st.subheader("Filtrare coloane numerice")
    for col in numeric_cols:
        col_data = df[col].dropna()
        if col_data.empty:
            continue

        try:
            arr = col_data.astype(float).to_numpy()
            is_int_like = np.issubdtype(col_data.dtype, np.integer) or np.all(np.isclose(arr % 1, 0))
        except Exception:
            is_int_like = np.issubdtype(col_data.dtype, np.integer)

        if is_int_like:
            min_val, max_val = int(col_data.min()), int(col_data.max())
            selected_range = st.slider(
                f"{col}",
                min_val,
                max_val,
                (min_val, max_val),
                step=1
            )
        else:
            min_val, max_val = float(col_data.min()), float(col_data.max())
            selected_range = st.slider(
                f"{col}",
                min_val,
                max_val,
                (min_val, max_val)
            )

        df_filtered = df_filtered[
            (df_filtered[col] >= selected_range[0]) &
            (df_filtered[col] <= selected_range[1])
        ]

    st.subheader("Filtrare coloane categorice")
    for col in categorical_cols:
        options = st.multiselect(
            f"{col}",
            sorted(df[col].dropna().unique()),
            default=None
        )
        if options:
            df_filtered = df_filtered[df_filtered[col].isin(options)]

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Rânduri inițiale", len(df))
    with col2:
        st.metric("Rânduri după filtrare", len(df_filtered))

    st.subheader("DataFrame filtrat")
    st.dataframe(df_filtered, use_container_width=True)

with tab2:
    st.header("📊 CERINȚA 2 – Explorare generală")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Număr rânduri", df.shape[0])
    with col2:
        st.metric("Număr coloane", df.shape[1])

    st.subheader("Tipuri de date")
    st.dataframe(df.dtypes.astype(str), use_container_width=True)

    st.subheader("Valori lipsă")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100

    missing_df = pd.DataFrame({
        "Missing values": missing,
        "Procent (%)": missing_pct
    }).query("`Missing values` > 0")

    if not missing_df.empty:
        st.dataframe(missing_df, use_container_width=True)

        fig = px.bar(
            missing_df,
            y="Procent (%)",
            title="Procent valori lipsă per coloană"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("Nu există valori lipsă.")

    st.subheader("Statistici descriptive – coloane numerice")
    st.dataframe(df[numeric_cols].describe(), use_container_width=True)

with tab3:
    st.header("📈 CERINȚA 3 – Analiză coloană numerică")

    selected_col = st.selectbox("Selectează coloană numerică", numeric_cols)

    bins = st.slider("Număr de bins", 10, 100, 30)

    fig_hist = px.histogram(
        df,
        x=selected_col,
        nbins=bins,
        title=f"Histogramă – {selected_col}"
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    fig_box = px.box(
        df,
        y=selected_col,
        title=f"Box Plot – {selected_col}"
    )
    st.plotly_chart(fig_box, use_container_width=True)

    st.subheader("Statistici")
    stats = {
        "Media": df[selected_col].mean(),
        "Mediana": df[selected_col].median(),
        "Deviația standard": df[selected_col].std(),
        "Skewness": df[selected_col].skew(),
        "Kurtosis": df[selected_col].kurtosis()
    }

    stats_rounded = {k: (round(v, 3) if pd.notnull(v) else v) for k, v in stats.items()}
    st.write(stats_rounded)

with tab4:
    st.header("📚 CERINȚA 4 – Analiză coloană categorică")

    selected_cat = st.selectbox("Selectează coloană categorică", categorical_cols)

    counts = df[selected_cat].value_counts()
    counts_pct = df[selected_cat].value_counts(normalize=True) * 100

    freq_df = pd.DataFrame({
        "Frecvență": counts,
        "Procent (%)": counts_pct
    })

    fig_bar = px.bar(
        freq_df,
        y="Frecvență",
        title=f"Distribuție – {selected_cat}"
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Tabel frecvențe")
    st.dataframe(freq_df, use_container_width=True)

with tab5:
    st.header("🔗 CERINȚA 5 – Corelații și outlieri")

    st.subheader("Matrice de corelație (Pearson)")
    corr = df[numeric_cols].corr()

    fig_corr = px.imshow(
        corr,
        text_auto=".2f",
        title="Heatmap corelații"
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    st.subheader("Scatter plot + coeficient Pearson")
    col_x = st.selectbox("Variabila X", numeric_cols, index=0)
    col_y = st.selectbox("Variabila Y", numeric_cols, index=1)

    Q1x = df[col_x].quantile(0.25)
    Q3x = df[col_x].quantile(0.75)
    IQRx = Q3x - Q1x
    lower_x = Q1x - 1.5 * IQRx
    upper_x = Q3x + 1.5 * IQRx
    mask_x = (df[col_x] < lower_x) | (df[col_x] > upper_x)

    Q1y = df[col_y].quantile(0.25)
    Q3y = df[col_y].quantile(0.75)
    IQRy = Q3y - Q1y
    lower_y = Q1y - 1.5 * IQRy
    upper_y = Q3y + 1.5 * IQRy
    mask_y = (df[col_y] < lower_y) | (df[col_y] > upper_y)

    outlier_mask = mask_x | mask_y

    df_plot = df.copy()
    df_plot['_Outlier'] = np.where(outlier_mask, 'Outlier', 'Normal')

    fig_scatter = px.scatter(
        df_plot,
        x=col_x,
        y=col_y,
        color='_Outlier',
        color_discrete_map={'Normal': '#1f77b4', 'Outlier': '#d62728'},
        title=f"{col_x} vs {col_y} (Outliers evidențiați)",
        hover_data=[col_x, col_y]
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    pearson = df[col_x].corr(df[col_y])
    st.metric("Coeficient Pearson", round(pearson, 3))

    if pd.isna(pearson):
        st.info("Coeficientul Pearson nu poate fi calculat (valori lipsă sau variabilă constantă).")
    else:
        strength = (
            "puternică" if abs(pearson) > 0.7 else
            ("moderată" if abs(pearson) > 0.3 else "slabă")
        )
        direction = "pozitivă" if pearson > 0 else ("negativă" if pearson < 0 else "neutru")
        st.info(f"Coeficientul Pearson între {col_x} și {col_y} este {pearson:.2f}, ceea ce indică o corelație {strength} și {direction}.")

    st.subheader("Detecție outlieri – metoda IQR")

    outlier_data = []
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        outliers = df[(df[col] < lower) | (df[col] > upper)]
        outlier_data.append({
            "Coloană": col,
            "Outlieri": len(outliers),
            "Procent (%)": round(len(outliers) / len(df) * 100, 2)
        })

    st.dataframe(pd.DataFrame(outlier_data), use_container_width=True)
