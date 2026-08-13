"""
NudgeFinance - Plataforma de Demonstração Interativa
Teste recomendações adaptativas de comunicação financeira
"""

import streamlit as st
import requests
import json
from datetime import datetime

# Page config
st.set_page_config(
    page_title="NudgeFinance - Teste Adaptativo",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS customizado
st.markdown("""
<style>
    .main {
        padding: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.5rem 0;
    }
    .recommendation-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    .reason-code {
        background: #f0f2f6;
        padding: 0.75rem;
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
        border-radius: 4px;
        font-family: monospace;
    }
    .success {
        background: #d4edda;
        border-left: 4px solid #28a745;
        color: #155724;
    }
    .warning {
        background: #fff3cd;
        border-left: 4px solid #ffc107;
        color: #856404;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.title("🏦 NudgeFinance")
st.subheader("Plataforma de Experimentação Adaptativa")
st.markdown("---")

# API Configuration
API_URL = "https://nudgefinance-api.onrender.com"

# Check if API is available
@st.cache_data(ttl=60)
def check_api():
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

api_available = check_api()

if not api_available:
    st.warning("⚠️ API ainda não está disponível. Usando modo demonstração.")
    demo_mode = True
else:
    demo_mode = False
    st.success("✅ API conectada e funcionando!")

st.markdown("---")

# Sidebar - Input Form
st.sidebar.header("📋 Dados do Cliente")

with st.sidebar.form("client_form"):
    st.markdown("### Perfil do Cliente")

    age = st.number_input(
        "Idade",
        min_value=18,
        max_value=100,
        value=34,
        help="Idade do cliente (18-100)"
    )

    job = st.selectbox(
        "Profissão",
        [
            "unknown", "admin.", "technician", "services", "management",
            "retired", "blue-collar", "unemployed", "entrepreneur",
            "housemaid", "self-employed", "student"
        ],
        index=2,
        help="Ocupação do cliente"
    )

    marital = st.selectbox(
        "Estado Civil",
        ["unknown", "married", "single", "divorced"],
        help="Estado civil do cliente"
    )

    education = st.selectbox(
        "Educação",
        ["unknown", "primary", "secondary", "tertiary"],
        help="Nível educacional"
    )

    poutcome = st.selectbox(
        "Resultado da Campanha Anterior",
        ["nonexistent", "success", "failure", "other"],
        help="Resultado de campanhas anteriores (impacta propensão)"
    )

    campaign = st.number_input(
        "Contatos Nesta Campanha",
        min_value=1,
        max_value=50,
        value=2,
        help="Número de contatos já realizados nesta campanha"
    )

    st.markdown("---")
    st.markdown("<small>⚠️ Guia: Se 'campaign' ≥ 6, guardrail ativa → restrito a cellular</small>", unsafe_allow_html=True)

    submit_button = st.form_submit_button(
        "🚀 OBTER RECOMENDAÇÃO",
        use_container_width=True,
        type="primary"
    )

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 📊 Resultado da Recomendação")

    if submit_button:
        client_data = {
            "age": age,
            "job": job,
            "marital": marital,
            "education": education,
            "poutcome": poutcome,
            "campaign": campaign
        }

        if demo_mode:
            # Modo demonstração
            st.info("💡 Modo demonstração ativo (API não disponível)")

            # Simular resposta
            if campaign >= 6:
                recommendation = "cellular|mon"
                reason_codes = [
                    "GUARDRAIL_FADIGA_CONTATO: restrito a canal cellular",
                    "TS_POSTERIOR: Beta(42,8) — conv. estimada 84%"
                ]
                demo_note = "**Guardrail ativado!** Cliente com fadiga de contato."
            else:
                recommendation = "cellular|tue"
                reason_codes = [
                    "TS_POSTERIOR: Beta(48,6) — conv. estimada 89%",
                    "CONTEXTO: sucesso em campanha anterior (propensão elevada)"
                ]
                demo_note = "Recomendação baseada em Thompson Sampling."

            channel, day = recommendation.split("|")
            day_names = {"mon": "Segunda", "tue": "Terça", "wed": "Quarta", "thu": "Quinta", "fri": "Sexta"}

            st.markdown(f"""
            <div class="recommendation-card">
                <h2>Canal: <strong>{channel.upper()}</strong></h2>
                <h3>Dia: <strong>{day_names.get(day, day).upper()}</strong></h3>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"_{demo_note}_")

        else:
            # Real API
            try:
                with st.spinner("🔄 Consultando política..."):
                    response = requests.post(
                        f"{API_URL}/recommend",
                        json=client_data,
                        timeout=10
                    )

                if response.status_code == 200:
                    result = response.json()

                    # Display recommendation
                    st.markdown(f"""
                    <div class="recommendation-card">
                        <h2>Canal: <strong>{result['channel'].upper()}</strong></h2>
                        <h3>Dia: <strong>{result['day_of_week'].upper()}</strong></h3>
                    </div>
                    """, unsafe_allow_html=True)

                    reason_codes = result.get("reason_codes", [])

                else:
                    st.error(f"❌ Erro {response.status_code}: {response.text}")
                    reason_codes = []

            except requests.exceptions.ConnectionError:
                st.error("❌ Não foi possível conectar à API. Tente novamente mais tarde.")
                reason_codes = []
            except Exception as e:
                st.error(f"❌ Erro: {str(e)}")
                reason_codes = []

        # Display reason codes
        if reason_codes:
            st.markdown("### 📋 Raciocínio da Recomendação")
            for i, code in enumerate(reason_codes, 1):
                if "GUARDRAIL" in code:
                    st.markdown(f'<div class="reason-code warning">⚠️ {code}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="reason-code success">✓ {code}</div>', unsafe_allow_html=True)

        # Display disclaimer
        st.info(
            "📌 **Aviso:** Esta é uma plataforma de apoio à decisão de comunicação. "
            "Não constitui recomendação de investimento. Decisões finais devem contar com análise humana."
        )

with col2:
    st.markdown("### 👤 Resumo do Cliente")
    with st.container(border=True):
        st.metric("Idade", f"{age} anos")
        st.metric("Profissão", job)
        st.metric("Contatos", campaign)
        if poutcome == "success":
            st.markdown("✅ **Histórico positivo**")
        else:
            st.markdown("ℹ️ Novo cliente ou histórico negativo")

# Footer with policy info
st.markdown("---")
st.markdown("### 📊 Sobre a Política")

if not demo_mode and api_available:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Algoritmo**")
        st.caption("Thompson Sampling (Bayesiano)")
    with col2:
        st.markdown("**Base de Dados**")
        st.caption("Bank Marketing (Kaggle)")
    with col3:
        st.markdown("**Braços**")
        st.caption("2 canais × 5 dias = 10")
else:
    st.info("🔗 Conecte-se à API para ver estatísticas da política treinada.")

st.markdown("<small>🔬 Datathon 7MLET • Pós-Tech FIAP | Fase 5</small>", unsafe_allow_html=True)
