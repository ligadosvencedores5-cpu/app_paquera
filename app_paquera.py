"""
Radar de Paquera 💘 — app Streamlit de arquivo único (usa a API da Groq)

Instalar:   pip install -r requirements.txt
Rodar:      streamlit run app_paquera.py

- Na entrada você digita seu nome e a chave da Groq (a chave fica só na sessão,
  nunca é gravada em arquivo nem entra no JSON dos casos).
- Cada caso pode ser baixado em JSON ou salvo na pasta ./casos
"""

import json
import re
from datetime import datetime
from pathlib import Path

import streamlit as st
from groq import AuthenticationError, BadRequestError, Groq, RateLimitError

# ----------------------------------------------------------------------------
# Configuração
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Radar de Paquera", page_icon="💘", layout="centered")

MODELOS_PADRAO = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
IGNORAR = ("whisper", "orpheus", "guard", "tts", "compound", "embed")
PASTA_CASOS = Path("casos")

OPCOES_VEJO = [
    "Sim, vejo com frequência",
    "Às vezes, por acaso",
    "Não vejo mais",
    "Nunca mais vi desde o dia",
]

# campo -> valor padrão
CAMPOS = {
    "nome_pessoa": "",
    "idade": "",
    "onde_conheci": "",
    "como_foi": "",
    "ainda_vejo": OPCOES_VEJO[0],
    "onde_mora": "",
    "lugares_frequenta": "",
    "interesses": "",
    "sinais_dela": "",
    "contatos_em_comum": "",
    "redes_contato": "",
    "meu_objetivo": "",
    "extras": "",
}

SYSTEM_PROMPT = """Você é um conselheiro de relacionamentos, simpático, honesto e direto.
O usuário vai descrever uma paquera. Responda SEMPRE em português do Brasil e
SOMENTE com um JSON válido neste formato:

{
  "compatibilidade": <inteiro 0-100>,
  "resumo": "<2-3 frases>",
  "pontos_fortes": ["..."],
  "pontos_de_atencao": ["..."],
  "vale_a_pena": "sim" | "talvez" | "nao",
  "justificativa": "<por que vale ou não a pena procurar>",
  "dicas_para_reencontrar": ["..."],
  "mensagem_sugerida": "<mensagem curta, leve e respeitosa, se houver um canal de contato; senão string vazia>",
  "proximos_passos": ["..."],
  "confianca": "baixa" | "media" | "alta"
}

Regras:
- Baseie a nota SÓ no que foi informado; se faltam dados, diga isso e use confiança baixa.
- Seja realista: não infle a nota para agradar. Considere sinais de interesse da pessoa.
- Dicas de reencontro devem ser SEMPRE éticas e respeitosas: voltar aos lugares e horários
  em que vocês se cruzaram, frequentar eventos/atividades em comum, pedir apresentação ou
  contato por amigos em comum, perfis públicos acessados por meio de conhecidos, uma mensagem
  simples e sem pressão. NUNCA sugira rastrear, seguir, ir à casa da pessoa, descobrir endereço,
  usar dados pessoais obtidos sem consentimento ou insistir após desinteresse.
- Se houver sinais claros de desinteresse ou a pessoa pediu distância, recomende deixar
  para lá com gentileza e coloque vale_a_pena = "nao".
- Máximo de 5 itens por lista."""

CHAT_PROMPT = """Você é um conselheiro de relacionamentos simpático, honesto e direto, conversando
em português do Brasil com o usuário sobre uma paquera. Abaixo estão os dados do caso e o parecer
que você já deu. Continue a conversa a partir deles: responda perguntas, ajude a ajustar mensagens,
planeje abordagens, atualize sua opinião se o usuário trouxer fatos novos.

Regras:
- Respostas curtas e naturais (em geral até 6 frases), sem formato JSON. Pode usar listas curtas.
- Seja realista: não infle expectativas para agradar.
- Sugira SOMENTE caminhos éticos e respeitosos. NUNCA ajude a rastrear, seguir, ir à casa da pessoa,
  descobrir endereço ou dados pessoais sem consentimento, nem a insistir após desinteresse.
  Se o usuário pedir isso, recuse com gentileza e ofereça uma alternativa respeitosa.
- Se houver sinais de desinteresse, ajude o usuário a lidar com isso e seguir em frente.

DADOS DO CASO:
{dados}

PARECER JÁ DADO:
{parecer}"""


# ----------------------------------------------------------------------------
# Funções auxiliares
# ----------------------------------------------------------------------------
def validar_chave(chave: str) -> tuple[bool, str]:
    try:
        Groq(api_key=chave).models.list()
        return True, ""
    except AuthenticationError:
        return False, "Chave inválida. Confira e tente de novo."
    except Exception as e:
        return False, f"Falha ao validar a chave: {e}"


def listar_modelos(chave: str) -> list[str]:
    """Busca na Groq os modelos de texto disponíveis (evita erro de modelo aposentado)."""
    try:
        ids = [m.id for m in Groq(api_key=chave).models.list().data]
        ids = [i for i in ids if not any(x in i.lower() for x in IGNORAR)]
        preferidos = [m for m in MODELOS_PADRAO if m in ids]
        outros = sorted(i for i in ids if i not in preferidos)
        return (preferidos + outros) or MODELOS_PADRAO
    except Exception:
        return MODELOS_PADRAO


def montar_texto(d: dict) -> str:
    rotulos = {
        "nome_pessoa": "Nome / apelido da pessoa",
        "idade": "Idade aproximada",
        "onde_conheci": "Onde e quando nos conhecemos",
        "como_foi": "Como foi a paquera",
        "ainda_vejo": "Ainda vejo a pessoa?",
        "onde_mora": "Onde mora (cidade/bairro, se sei)",
        "lugares_frequenta": "Lugares/horários que ela frequenta",
        "interesses": "Interesses e coisas em comum",
        "sinais_dela": "Sinais de interesse (ou desinteresse) dela",
        "contatos_em_comum": "Amigos/contatos em comum",
        "redes_contato": "Contato ou redes que já tenho",
        "meu_objetivo": "O que eu busco",
        "extras": "Outras observações",
    }
    return "\n".join(f"- {rotulos[k]}: {d.get(k) or '(não informado)'}" for k in rotulos)


def analisar(chave: str, modelo: str, dados: dict) -> dict:
    cliente = Groq(api_key=chave)
    mensagens = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Dados da paquera:\n" + montar_texto(dados)},
    ]
    try:
        try:
            resp = cliente.chat.completions.create(
                model=modelo,
                temperature=0.5,
                response_format={"type": "json_object"},
                messages=mensagens,
            )
        except BadRequestError:
            # alguns modelos não aceitam response_format: tenta sem ele
            resp = cliente.chat.completions.create(
                model=modelo, temperature=0.5, messages=mensagens
            )
    except RateLimitError:
        raise RuntimeError("Limite do plano gratuito atingido. Espere um pouco e tente de novo.")
    except AuthenticationError:
        raise RuntimeError("Chave inválida. Saia e entre de novo com a chave correta.")
    texto = resp.choices[0].message.content or ""
    try:
        return json.loads(texto)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", texto, re.S)
        if m:
            return json.loads(m.group(0))
        raise RuntimeError("A IA devolveu uma resposta fora do formato. Tente novamente.")


def conversar(chave: str, modelo: str, dados: dict, resultado: dict, historico: list):
    """Gera a resposta do chat aos poucos (streaming)."""
    sistema = CHAT_PROMPT.format(
        dados=montar_texto(dados),
        parecer=json.dumps(resultado, ensure_ascii=False),
    )
    mensagens = [{"role": "system", "content": sistema}] + historico[-30:]
    try:
        stream = Groq(api_key=chave).chat.completions.create(
            model=modelo, temperature=0.7, messages=mensagens, stream=True
        )
        for chunk in stream:
            trecho = chunk.choices[0].delta.content if chunk.choices else None
            if trecho:
                yield trecho
    except RateLimitError:
        yield "⚠️ Limite do plano gratuito atingido. Espere um pouco e tente de novo."
    except AuthenticationError:
        yield "⚠️ Chave inválida. Saia e entre de novo com a chave correta."
    except Exception as e:
        yield f"⚠️ Erro ao conversar: {e}"


def slug(texto: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", texto.strip().lower()).strip("-")
    return s or "caso"


def montar_caso(dados: dict, resultado: dict | None, chat: list | None = None) -> dict:
    return {
        "versao": 2,
        "salvo_em": datetime.now().isoformat(timespec="seconds"),
        "dados": dados,
        "resultado": resultado,
        "chat": chat or [],
    }


def salvar_local(caso: dict) -> Path:
    PASTA_CASOS.mkdir(exist_ok=True)
    nome = slug(caso["dados"].get("nome_pessoa", ""))
    carimbo = datetime.now().strftime("%Y%m%d-%H%M%S")
    caminho = PASTA_CASOS / f"{nome}_{carimbo}.json"
    caminho.write_text(json.dumps(caso, ensure_ascii=False, indent=2), encoding="utf-8")
    return caminho


def carregar_caso(caso: dict):
    dados = caso.get("dados", {})
    for k, padrao in CAMPOS.items():
        valor = dados.get(k, padrao)
        if k == "ainda_vejo" and valor not in OPCOES_VEJO:
            valor = OPCOES_VEJO[0]
        st.session_state[f"f_{k}"] = valor
    st.session_state["resultado"] = caso.get("resultado")
    st.session_state["chat"] = caso.get("chat", [])


def lista(titulo: str, itens):
    if itens:
        st.markdown(f"**{titulo}**")
        for i in itens:
            st.markdown(f"- {i}")


# ----------------------------------------------------------------------------
# Tela de entrada
# ----------------------------------------------------------------------------
def tela_entrada():
    st.title("💘 Radar de Paquera")
    st.caption("Conte o que você tem e receba um grau de compatibilidade e dicas.")
    with st.form("entrada"):
        nome = st.text_input("Seu nome")
        chave = st.text_input("Chave da Groq", type="password", placeholder="gsk_...")
        entrar = st.form_submit_button("Entrar", use_container_width=True)
    st.caption("Chave grátis em console.groq.com. Ela fica só na memória desta sessão.")
    if entrar:
        if not nome.strip() or not chave.strip():
            st.error("Preencha o nome e a chave.")
            return
        with st.spinner("Validando chave..."):
            ok, msg = validar_chave(chave.strip())
        if ok:
            st.session_state["usuario"] = nome.strip()
            st.session_state["chave"] = chave.strip()
            st.rerun()
        else:
            st.error(msg)


# ----------------------------------------------------------------------------
# App principal
# ----------------------------------------------------------------------------
def app():
    # Barra lateral (renderiza antes do formulário para poder carregar casos)
    with st.sidebar:
        st.write(f"Olá, **{st.session_state['usuario']}** 👋")
        if "modelos" not in st.session_state:
            st.session_state["modelos"] = listar_modelos(st.session_state["chave"])
        st.session_state["modelo"] = st.selectbox("Modelo", st.session_state["modelos"])

        st.divider()
        st.subheader("Casos salvos")
        arquivos = sorted(PASTA_CASOS.glob("*.json"), reverse=True) if PASTA_CASOS.exists() else []
        if arquivos:
            escolhido = st.selectbox("Pasta ./casos", arquivos, format_func=lambda p: p.stem)
            if st.button("Abrir caso", use_container_width=True):
                try:
                    carregar_caso(json.loads(escolhido.read_text(encoding="utf-8")))
                    st.rerun()
                except Exception as e:
                    st.error(f"Não consegui abrir: {e}")
        else:
            st.caption("Nenhum caso salvo ainda.")

        enviado = st.file_uploader("Ou carregue um JSON", type="json")
        if enviado is not None and st.session_state.get("ultimo_upload") != enviado.name:
            try:
                carregar_caso(json.load(enviado))
                st.session_state["ultimo_upload"] = enviado.name
                st.rerun()
            except Exception as e:
                st.error(f"JSON inválido: {e}")

        st.divider()
        if st.button("Sair", use_container_width=True):
            st.session_state.clear()
            st.rerun()

    # Valores padrão
    for k, v in CAMPOS.items():
        st.session_state.setdefault(f"f_{k}", v)
    st.session_state.setdefault("resultado", None)
    st.session_state.setdefault("chat", [])

    st.title("💘 Radar de Paquera")

    st.subheader("Sobre a pessoa")
    c1, c2 = st.columns([2, 1])
    c1.text_input("Nome ou apelido", key="f_nome_pessoa")
    c2.text_input("Idade aproximada", key="f_idade")
    st.text_area("Onde e quando vocês se conheceram?", key="f_onde_conheci", height=80)
    st.text_area("Como foi a paquera? (conversa, clima, o que rolou)", key="f_como_foi", height=130)
    st.selectbox("Você ainda vê a pessoa?", OPCOES_VEJO, key="f_ainda_vejo")
    st.text_input("Onde ela mora (cidade/bairro, só se você já sabe)", key="f_onde_mora")
    st.text_input("Lugares e horários que ela costuma frequentar", key="f_lugares_frequenta")
    st.text_area("Interesses e coisas em comum", key="f_interesses", height=80)
    st.text_area("Sinais de interesse (ou de desinteresse) dela", key="f_sinais_dela", height=80)
    st.text_input("Amigos ou contatos em comum", key="f_contatos_em_comum")
    st.text_input("Contato/redes que você já tem dela", key="f_redes_contato")
    st.text_input("O que você busca? (namoro, conhecer melhor, amizade...)", key="f_meu_objetivo")
    st.text_area("Mais alguma coisa?", key="f_extras", height=80)

    dados = {k: st.session_state.get(f"f_{k}", v) for k, v in CAMPOS.items()}

    if st.button("🔍 Analisar compatibilidade", type="primary", use_container_width=True):
        if not (dados["como_foi"].strip() or dados["onde_conheci"].strip()):
            st.warning("Conte pelo menos onde se conheceram ou como foi a paquera.")
        else:
            try:
                with st.spinner("Analisando..."):
                    st.session_state["resultado"] = analisar(
                        st.session_state["chave"], st.session_state["modelo"], dados
                    )
            except Exception as e:
                st.error(str(e))

    res = st.session_state.get("resultado")
    if res:
        st.divider()
        st.header("Resultado")
        nota = int(res.get("compatibilidade", 0) or 0)
        nota = max(0, min(100, nota))
        m1, m2, m3 = st.columns(3)
        m1.metric("Compatibilidade", f"{nota}%")
        vale = {"sim": "Sim ✅", "talvez": "Talvez 🤔", "nao": "Melhor não ❌"}.get(
            str(res.get("vale_a_pena", "")).lower(), "—"
        )
        m2.metric("Vale procurar?", vale)
        m3.metric("Confiança", str(res.get("confianca", "—")).capitalize())
        st.progress(nota / 100)

        st.write(res.get("resumo", ""))
        if res.get("justificativa"):
            st.info(res["justificativa"])

        a, b = st.columns(2)
        with a:
            lista("✅ Pontos fortes", res.get("pontos_fortes"))
        with b:
            lista("⚠️ Pontos de atenção", res.get("pontos_de_atencao"))

        lista("🧭 Dicas para reencontrar", res.get("dicas_para_reencontrar"))
        if res.get("mensagem_sugerida"):
            st.markdown("**💬 Mensagem sugerida**")
            st.code(res["mensagem_sugerida"], language=None)
        lista("👣 Próximos passos", res.get("proximos_passos"))

    # Chat contínuo depois do parecer
    if res:
        st.divider()
        st.header("💬 Continue a conversa")
        st.caption("Pergunte, peça ajuda com mensagens, conte novidades. O chat não tem limite.")
        for m in st.session_state["chat"]:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
        if st.session_state["chat"] and st.button("🧹 Limpar conversa"):
            st.session_state["chat"] = []
            st.rerun()
        pergunta = st.chat_input("Digite sua mensagem...")
        if pergunta:
            with st.chat_message("user"):
                st.markdown(pergunta)
            st.session_state["chat"].append({"role": "user", "content": pergunta})
            with st.chat_message("assistant"):
                resposta = st.write_stream(
                    conversar(
                        st.session_state["chave"],
                        st.session_state["modelo"],
                        dados,
                        res,
                        st.session_state["chat"],
                    )
                )
            st.session_state["chat"].append({"role": "assistant", "content": resposta})

    # Salvar caso
    st.divider()
    st.subheader("Salvar caso")
    caso = montar_caso(dados, res, st.session_state["chat"])
    s1, s2 = st.columns(2)
    nome_arquivo = f"{slug(dados['nome_pessoa'])}_{datetime.now():%Y%m%d-%H%M}.json"
    s1.download_button(
        "⬇️ Baixar JSON",
        data=json.dumps(caso, ensure_ascii=False, indent=2),
        file_name=nome_arquivo,
        mime="application/json",
        use_container_width=True,
    )
    if s2.button("💾 Salvar na pasta ./casos", use_container_width=True):
        try:
            caminho = salvar_local(caso)
            st.success(f"Salvo em {caminho}")
        except Exception as e:
            st.error(f"Não consegui salvar: {e}")

    st.caption(
        "Respeite a vontade da outra pessoa: se não houver abertura, deixe para lá. "
        "A chave da Groq nunca é salva nos arquivos."
    )


# ----------------------------------------------------------------------------
if "chave" not in st.session_state:
    tela_entrada()
else:
    app()
