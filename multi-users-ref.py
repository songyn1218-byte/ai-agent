import logging
import os
import re
import tempfile
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import create_client


def _setup_logging() -> logging.Logger:
    os.makedirs("logs", exist_ok=True)
    log_path = os.path.join("logs", f"multi_users_{datetime.now().strftime('%Y%m%d')}.log")

    logger = logging.getLogger("multi_users_rag")
    logger.setLevel(logging.WARNING)

    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s")

        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(logging.WARNING)
        fh.setFormatter(fmt)

        ch = logging.StreamHandler()
        ch.setLevel(logging.WARNING)
        ch.setFormatter(fmt)

        logger.addHandler(fh)
        logger.addHandler(ch)

    noisy = ["httpx", "httpcore", "urllib3", "openai", "langchain", "langchain_openai"]
    for name in noisy:
        lg = logging.getLogger(name)
        lg.setLevel(logging.ERROR)
        lg.propagate = False

    return logger


LOGGER = _setup_logging()


class SupabaseTablesMissingError(RuntimeError):
    """PostgREST PGRST205 등: API 스키마에 필요한 테이블이 없을 때."""


def _is_postgrest_missing_relation(err: Exception) -> bool:
    s = str(err)
    if "PGRST205" in s:
        return True
    if "스키마 캐시" in s and "찾을 수 없" in s:
        return True
    try:
        if err.args and isinstance(err.args[0], dict):
            return err.args[0].get("code") == "PGRST205"
    except Exception:
        pass
    return False


def _supabase_setup_hint() -> str:
    return (
        "Supabase에 `public.sessions`(user_id 포함), `chat_messages`, `vector_documents` 및 "
        "함수 `match_vector_documents`가 아직 없습니다 (PostgREST **PGRST205**).\n\n"
        "**해결 방법**\n"
        "1. **Supabase 대시보드** → **SQL Editor**\n"
        "2. `7.MultiService/code/multi-users-ref.sql` **전체**를 붙여넣고 **Run**\n"
        "3. 실행 후 **10~30초** 대기 후 앱 **새로고침**\n\n"
        "`SUPABASE_URL`이 SQL을 실행한 프로젝트와 같은지 확인하세요."
    )


def _exec_supabase(fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except Exception as e:
        if _is_postgrest_missing_relation(e):
            raise SupabaseTablesMissingError(_supabase_setup_hint()) from e
        raise


def remove_separators(text: str) -> str:
    try:
        text = re.sub(r"~~(.*?)~~", r"\1", text, flags=re.DOTALL)
        text = re.sub(r"(?m)^[ \t]*(-{3,}|={3,}|_{3,})[ \t]*$", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        return text
    except Exception:
        return text


def _sync_env_var(name: str, value: str) -> None:
    v = (value or "").strip()
    if v:
        os.environ[name] = v
    else:
        os.environ.pop(name, None)


def _openai_key_missing_message(openai_k: str) -> Optional[str]:
    if not (openai_k or "").strip():
        return "OpenAI API 키를 사이드바에 입력해 주세요."
    return None


def get_llm(model_name: str = "gpt-4o-mini") -> Any:
    if model_name != "gpt-4o-mini":
        raise RuntimeError("요구사항에 따라 gpt-4o-mini만 사용합니다.")
    return ChatOpenAI(model="gpt-4o-mini", temperature=0.7, streaming=True)


def _heading_instructions() -> str:
    return (
        "답변은 반드시 헤딩(# ## ###)을 사용하여 구조화해 주세요.\n"
        "주요 주제는 # (H1), 세부 내용은 ## (H2), 구체적 설명은 ### (H3)로 구분해 주세요.\n"
        "답변은 서술형으로 작성하되 존대말을 사용하고, 완전한 문장으로 서술해 주세요.\n"
        "구분선(---, ===, ___)과 취소선(~~텍스트~~)은 사용하지 마세요.\n"
        "참조 표시나 출처 문구를 사용하지 마세요.\n"
    )


def _messages_from_history(history: List[Dict[str, str]]) -> List[Tuple[str, str]]:
    msgs: List[Tuple[str, str]] = []
    for m in history:
        role = m.get("role", "")
        content = m.get("content", "")
        if role in ("user", "assistant") and content:
            msgs.append((role, content))
    return msgs


def _vector_embedding_to_str(embedding: List[float]) -> str:
    return "[" + ", ".join(map(str, embedding)) + "]"


def _stream_llm(llm: Any, messages: List[Tuple[str, str]], placeholder: Any) -> str:
    acc = ""
    try:
        for chunk in llm.stream(messages):
            part = getattr(chunk, "content", None)
            if part is None and isinstance(chunk, str):
                part = chunk
            if not part:
                continue
            acc += str(part)
            cleaned = remove_separators(acc)
            placeholder.markdown(
                f"<div class='chat-bubble chat-assistant'><div class='chat-role'>도우미</div>{cleaned}</div>",
                unsafe_allow_html=True,
            )
        return remove_separators(acc)
    except Exception as e:
        LOGGER.exception("Streaming failed")
        raise e


def _build_followups(llm: Any, user_question: str, assistant_answer: str) -> List[str]:
    prompt = (
        "아래 대화에 기반하여 사용자가 다음에 물어볼 수 있는 질문 3개를 생성해 주세요.\n"
        "조건:\n"
        "- 질문만 출력\n"
        "- 각 줄에 하나씩\n"
        "- 번호(1., 2., 3.)는 포함하지 말 것\n\n"
        f"사용자 질문:\n{user_question}\n\n"
        f"도우미 답변:\n{assistant_answer}\n"
    )
    try:
        resp = llm.invoke([("system", _heading_instructions()), ("user", prompt)])
        raw = remove_separators(getattr(resp, "content", str(resp))).strip()
        lines = [re.sub(r"^\s*[-*•\d.]+\s*", "", x).strip() for x in raw.splitlines()]
        lines = [x for x in lines if x]
        return lines[:3]
    except Exception:
        return []


def _create_supabase_client() -> Any:
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_ANON_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise RuntimeError(
            "Streamlit Secrets 또는 환경변수에 SUPABASE_URL 과 "
            "SUPABASE_ANON_KEY (또는 SUPABASE_SERVICE_ROLE_KEY)를 설정해 주세요."
        )
    return create_client(url, key)


def _auth_error_text(exc: Exception) -> str:
    """Supabase Auth 예외에서 사용자에게 보일 메시지 추출."""
    raw = str(exc).strip()
    low = raw.lower()
    for attr in ("message", "msg"):
        v = getattr(exc, attr, None)
        if isinstance(v, str) and v.strip():
            return v.strip()
    try:
        a0 = exc.args[0] if exc.args else None
        if isinstance(a0, dict):
            return str(a0.get("message") or a0.get("msg") or a0.get("error_description") or raw)
    except Exception:
        pass
    if "already been registered" in low or "user already registered" in low or "already registered" in low:
        return (
            "이미 가입된 이메일입니다. **로그인**을 눌러 주세요. "
            "비밀번호를 잊었다면 Supabase 대시보드에서 초기화하거나 비밀번호 재설정 플로우를 추가하세요."
        )
    if "invalid" in low and "email" in low:
        return "이메일 형식이 올바른지 확인해 주세요."
    if "password" in low and ("6" in raw or "short" in low or "least" in low):
        return "비밀번호가 너무 짧습니다. Supabase 프로젝트의 비밀번호 최소 길이를 확인해 주세요."
    return raw


def _signup_rate_limit_hint(exc: Exception) -> Optional[str]:
    """Supabase Auth: 'For security purposes, you can only request this after N seconds'."""
    raw = str(exc)
    low = raw.lower()
    if "security purposes" in low and "seconds" in low:
        m = re.search(r"after (\d+) seconds", raw, re.IGNORECASE)
        sec = m.group(1) if m else "60"
        return (
            f"**요청이 너무 잦습니다.** Supabase가 보안상 **{sec}초 후**에만 다시 시도할 수 있게 막았습니다.\n\n"
            "- 타이머가 끝날 때까지 기다린 뒤 **회원가입**을 한 번만 눌러 주세요.\n"
            "- 가입 메일을 이미 받았다면 **로그인**을 사용해 보세요.\n"
            "- 대시보드 **Authentication → Users**에 계정이 생겼는지 확인할 수 있습니다."
        )
    if "rate limit" in low or "too many requests" in low:
        return (
            "**Supabase 인증 서버의 호출 제한**입니다. Streamlit 앱 코드로는 해제할 수 없습니다.\n\n"
            "- **1~2분 대기** 후 다시 시도하거나, 이미 가입했다면 **로그인**을 사용하세요.\n"
            "- 프로젝트에서 한도를 올리려면 대시보드 **Authentication → Rate Limits** 를 확인하세요. "
            "(일부 항목만 조정 가능합니다.)\n"
            "- 설명: [Supabase Auth rate limits](https://supabase.com/docs/guides/auth/rate-limits)"
        )
    return None


def _signup_help_after_no_session(email: str) -> None:
    """이메일 확인이 켜진 프로젝트: 가입은 됐지만 세션이 없을 때 안내."""
    st.session_state.auth_signup_check_email = email.strip()


def _restore_auth(supabase: Any) -> None:
    at = st.session_state.get("sb_access_token")
    rt = st.session_state.get("sb_refresh_token")
    if at and rt:
        try:
            supabase.auth.set_session(at, rt)
        except Exception:
            st.session_state.pop("sb_access_token", None)
            st.session_state.pop("sb_refresh_token", None)


def _current_user_id(supabase: Any) -> Optional[str]:
    try:
        u = supabase.auth.get_user()
        if u and getattr(u, "user", None) and u.user.id:
            return str(u.user.id)
    except Exception:
        return None
    return None


def _logout(supabase: Any) -> None:
    try:
        supabase.auth.sign_out()
    except Exception:
        pass
    for k in (
        "sb_access_token",
        "sb_refresh_token",
        "app_initialized",
        "chat_history",
        "processed_files",
        "current_session_id",
        "session_title_saved",
        "selected_saved_session_id",
        "vectordb_files_cache",
    ):
        st.session_state.pop(k, None)


def list_saved_sessions(supabase: Any, user_id: str) -> List[Dict[str, Any]]:
    res = _exec_supabase(
        lambda: supabase.table("sessions")
        .select("id,title,created_at")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .execute()
    )
    return list(getattr(res, "data", []) or [])


def session_exists(supabase: Any, session_id: str, user_id: str) -> bool:
    res = _exec_supabase(
        lambda: supabase.table("sessions")
        .select("id")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    return bool(getattr(res, "data", None))


def insert_session_row(supabase: Any, session_id: str, title: str, user_id: str) -> None:
    if session_exists(supabase, session_id, user_id):
        _exec_supabase(
            lambda: supabase.table("sessions")
            .update({"title": title})
            .eq("id", session_id)
            .eq("user_id", user_id)
            .execute()
        )
        return
    _exec_supabase(
        lambda: supabase.table("sessions")
        .insert({"id": session_id, "title": title, "user_id": user_id})
        .execute()
    )


def ensure_session_row(supabase: Any, session_id: str, user_id: str) -> None:
    if session_exists(supabase, session_id, user_id):
        return
    _exec_supabase(
        lambda: supabase.table("sessions")
        .insert({"id": session_id, "title": None, "user_id": user_id})
        .execute()
    )


def load_chat_history(supabase: Any, session_id: str) -> List[Dict[str, str]]:
    res = _exec_supabase(
        lambda: supabase.table("chat_messages")
        .select("role,content,created_at")
        .eq("session_id", session_id)
        .order("created_at", desc=False)
        .execute()
    )
    rows = getattr(res, "data", []) or []
    out: List[Dict[str, str]] = []
    for r in rows:
        out.append({"role": str(r.get("role", "")), "content": str(r.get("content", ""))})
    return out


def distinct_vector_file_names(supabase: Any, session_id: str) -> List[str]:
    res = _exec_supabase(
        lambda: supabase.table("vector_documents")
        .select("file_name")
        .eq("session_id", session_id)
        .order("file_name", desc=False)
        .execute()
    )
    rows = getattr(res, "data", []) or []
    names = sorted({str(r.get("file_name", "")) for r in rows if r.get("file_name") is not None})
    return [n for n in names if n]


def delete_session_everything(supabase: Any, session_id: str) -> None:
    _exec_supabase(lambda: supabase.table("chat_messages").delete().eq("session_id", session_id).execute())
    _exec_supabase(lambda: supabase.table("vector_documents").delete().eq("session_id", session_id).execute())
    _exec_supabase(lambda: supabase.table("sessions").delete().eq("id", session_id).execute())


def generate_session_title(llm: Any, first_question: str, first_answer: str) -> str:
    prompt = (
        "아래 내용(사용자 질문 + 도우미 답변)을 바탕으로 세션 제목을 생성해 주세요.\n"
        "- 1줄만 출력\n"
        "- 너무 길지 않게(대략 12~25자 내)\n"
        "- 따옴표 없이 제목 문자열만 출력\n\n"
        f"사용자 질문:\n{first_question}\n\n"
        f"도우미 답변(요약용):\n{first_answer}\n"
    )
    resp = llm.invoke([("system", "당신은 제목 생성기입니다."), ("user", prompt)])
    raw = remove_separators(getattr(resp, "content", str(resp))).strip()
    first_line = raw.splitlines()[0].strip() if raw else raw
    return first_line[:80] if first_line else "새 세션"


def process_pdfs_to_supabase_vectors(
    supabase: Any,
    uploaded_files: List[Any],
    session_id: str,
    user_id: str,
) -> None:
    if not uploaded_files:
        return

    ensure_session_row(supabase, session_id, user_id)

    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []

    batch_size = 10
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

    try:
        embeddings_model = OpenAIEmbeddings()
    except Exception as e:
        raise RuntimeError("PDF 벡터 저장에는 OpenAI API 키(임베딩)가 필요합니다. 사이드바에서 입력해 주세요.") from e

    for f in uploaded_files:
        file_name = getattr(f, "name", None) or ""
        if not file_name:
            continue

        exists_res = _exec_supabase(
            lambda: supabase.table("vector_documents")
            .select("id")
            .eq("session_id", session_id)
            .eq("file_name", file_name)
            .limit(1)
            .execute()
        )
        if getattr(exists_res, "data", None):
            if file_name not in st.session_state.processed_files:
                st.session_state.processed_files.append(file_name)
            continue

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(f.read())
            tmp_path = tmp.name

        try:
            docs = PyPDFLoader(tmp_path).load()
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

        splits = text_splitter.split_documents(docs)
        rows_to_insert: List[Dict[str, Any]] = []
        for i in range(0, len(splits), batch_size):
            batch = splits[i : i + batch_size]
            texts = [d.page_content for d in batch]
            embs = embeddings_model.embed_documents(texts)

            for j, d in enumerate(batch):
                page = d.metadata.get("page") if isinstance(d.metadata, dict) else None
                chunk_index = i + j
                embedding_str = _vector_embedding_to_str(embs[j])
                rows_to_insert.append(
                    {
                        "session_id": session_id,
                        "file_name": file_name,
                        "chunk_text": d.page_content,
                        "embedding": embedding_str,
                        "chunk_index": chunk_index,
                        "page_number": int(page) if page is not None else None,
                    }
                )

            _exec_supabase(lambda: supabase.table("vector_documents").insert(rows_to_insert).execute())
            rows_to_insert = []

        if file_name not in st.session_state.processed_files:
            st.session_state.processed_files.append(file_name)


def rag_answer(
    supabase: Any,
    llm: Any,
    question: str,
    session_id: str,
    conversation_history: List[Dict[str, str]],
    placeholder: Any,
) -> str:
    embeddings_model = OpenAIEmbeddings()
    query_emb = embeddings_model.embed_query(question)
    query_embedding_str = _vector_embedding_to_str(query_emb)

    res = _exec_supabase(
        lambda: supabase.rpc(
            "match_vector_documents",
            {
                "session_id": session_id,
                "query_embedding": query_embedding_str,
                "match_count": 10,
            },
        ).execute()
    )
    rows = getattr(res, "data", []) or []
    chunks = [str(r.get("chunk_text", "")) for r in rows if r.get("chunk_text") is not None]
    chunks = [c for c in chunks if c.strip()]

    if not chunks:
        raise RuntimeError("현재 세션에 대한 검색용 문서가 없습니다. 먼저 PDF 파일을 처리해 주세요.")

    context = "\n\n".join(chunks[:10])
    memory_text = "\n".join([f"{m.get('role')}: {m.get('content')}" for m in conversation_history[-50:] if m.get("content")])

    system = _heading_instructions()
    user_prompt = (
        "아래는 참고 문서 내용입니다. 문서 범위 내에서 최대한 정확히 답변해 주세요.\n\n"
        f"[대화 맥락]\n{memory_text}\n\n"
        f"[문서 내용]\n{context}\n\n"
        f"[질문]\n{question}\n"
    )
    messages = [("system", system), ("user", user_prompt)]
    return _stream_llm(llm, messages, placeholder=placeholder)


def main() -> None:
    load_dotenv()

    st.set_page_config(page_title="PDF 멀티유저 멀티세션 RAG", page_icon="📚", layout="wide")
    st.markdown(
        """
<style>
h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }

.chat-bubble { padding: 12px 14px; border-radius: 14px; margin: 10px 0; line-height: 1.6; }
.chat-user { background: rgba(255, 105, 180, 0.12); border: 1px solid rgba(255, 105, 180, 0.35); }
.chat-assistant { background: rgba(31, 119, 180, 0.08); border: 1px solid rgba(31, 119, 180, 0.25); }
.chat-role { font-weight: 700; margin-bottom: 6px; opacity: 0.85; }

button[kind="primary"] { background-color: #ff69b4 !important; border-color: #ff69b4 !important; }
</style>
        """,
        unsafe_allow_html=True,
    )

    left, mid, right = st.columns([2, 6, 2])
    with left:
        logo_path = os.path.join(os.getcwd(), "대전광역시.png")
        if os.path.exists(logo_path):
            st.image(logo_path, width=180)
        else:
            st.markdown("📚")
    with mid:
        st.markdown(
            """
<div style="text-align:center; font-size:3rem !important; font-weight:800;">
  <span style="color:#1f77b4;">PDF 기반 멀티유저</span>
  <span style="color:#ffd700;">멀티세션 RAG 챗봇</span>
</div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.write("")

    supabase = _create_supabase_client()

    st.sidebar.markdown("## API 키 (브라우저 세션에만 저장)")
    st.sidebar.caption("Streamlit Cloud에는 Secrets에 Supabase만 넣고, OpenAI 키는 사용자가 여기에 입력합니다.")
    openai_key = st.sidebar.text_input("OpenAI API Key", type="password", key="api_openai")

    _sync_env_var("OPENAI_API_KEY", openai_key)

    _restore_auth(supabase)

    st.sidebar.markdown("## 계정 (Supabase Auth)")
    st.sidebar.caption(
        "인증 요청은 Supabase 쪽에서 짧은 시간에 많이 보내면 차단될 수 있습니다. "
        "차단 시 대시보드 **Authentication → Rate Limits** 또는 잠시 후 재시도하세요."
    )
    login_id = st.sidebar.text_input("로그인 ID (이메일)", key="auth_email")
    login_pw = st.sidebar.text_input("비밀번호", type="password", key="auth_pw")

    c_up, c_in, c_out = st.sidebar.columns(3)
    with c_up:
        if st.button("회원가입", use_container_width=True):
            if not login_id.strip() or not login_pw:
                st.sidebar.warning("이메일과 비밀번호를 입력해 주세요.")
            else:
                st.session_state.pop("auth_signup_check_email", None)
                try:
                    res = supabase.auth.sign_up({"email": login_id.strip(), "password": login_pw})
                    user = getattr(res, "user", None)
                    if not user:
                        st.sidebar.error(
                            "회원가입 응답에 사용자 정보가 없습니다. "
                            "대시보드 **Authentication → Providers → Email** 에서 이메일 가입이 켜져 있는지 확인하세요."
                        )
                    elif res.session:
                        st.session_state.sb_access_token = res.session.access_token
                        st.session_state.sb_refresh_token = res.session.refresh_token
                        st.session_state.pop("auth_signup_check_email", None)
                        st.sidebar.success("가입이 완료되어 로그인되었습니다.")
                        st.rerun()
                    else:
                        _signup_help_after_no_session(login_id.strip())
                        st.sidebar.success(
                            "가입 요청을 받았습니다. **이메일의 인증 링크**를 누른 뒤, 같은 화면에서 **로그인**하세요."
                        )
                        st.rerun()
                except Exception as e:
                    st.session_state.pop("auth_signup_check_email", None)
                    hint = _signup_rate_limit_hint(e)
                    if hint:
                        st.sidebar.error(hint)
                    else:
                        st.sidebar.error(f"회원가입 실패: {_auth_error_text(e)}")
    with c_in:
        if st.button("로그인", use_container_width=True):
            if not login_id.strip() or not login_pw:
                st.sidebar.warning("이메일과 비밀번호를 입력해 주세요.")
            else:
                try:
                    res = supabase.auth.sign_in_with_password({"email": login_id.strip(), "password": login_pw})
                    if not res.session:
                        st.sidebar.error("로그인 세션을 받지 못했습니다.")
                    else:
                        st.session_state.sb_access_token = res.session.access_token
                        st.session_state.sb_refresh_token = res.session.refresh_token
                        st.session_state.pop("auth_signup_check_email", None)
                        for k in (
                            "app_initialized",
                            "chat_history",
                            "processed_files",
                            "current_session_id",
                            "session_title_saved",
                            "selected_saved_session_id",
                            "vectordb_files_cache",
                        ):
                            st.session_state.pop(k, None)
                        st.rerun()
                except Exception as e:
                    st.sidebar.error(f"로그인 실패: {_auth_error_text(e)}")
    with c_out:
        if st.button("로그아웃", use_container_width=True):
            _logout(supabase)
            st.rerun()

    user_id = _current_user_id(supabase)
    if not user_id:
        pending_email = st.session_state.get("auth_signup_check_email")
        if pending_email:
            st.info(
                f"`{pending_email}`(으)로 **인증 메일**을 보냈습니다. 메일의 링크를 누른 뒤, "
                "아래 사이드바에서 **로그인**하면 앱을 쓸 수 있습니다.\n\n"
                "메일이 안 오면 스팸함을 확인하거나, Supabase **Authentication → Users**에 사용자가 생겼는지 보세요."
            )
        else:
            st.info("사이드바에서 **로그인** 또는 **회원가입** 후 이용할 수 있습니다.")
        st.stop()

    prof_email: Optional[str] = None
    try:
        gu = supabase.auth.get_user()
        if gu and gu.user:
            prof_email = getattr(gu.user, "email", None)
    except Exception:
        pass
    st.sidebar.markdown(f"**로그인 사용자**  \n`{prof_email or login_id.strip() or '—'}`")

    st.sidebar.markdown("## LLM 모델 선택")
    model_name = st.sidebar.radio(
        "LLM 모델",
        ["gpt-4o-mini"],
        index=0,
        label_visibility="collapsed",
        key="llm_model_name",
    )
    err_llm = _openai_key_missing_message(openai_key)
    if err_llm:
        st.sidebar.warning(err_llm)

    if "app_initialized" not in st.session_state:
        st.session_state.app_initialized = True
        st.session_state.chat_history = []
        st.session_state.processed_files = []
        st.session_state.current_session_id = str(uuid.uuid4())
        st.session_state.session_title_saved = False
        st.session_state.selected_saved_session_id = None
        st.session_state.vectordb_files_cache = []

        init_sessions = list_saved_sessions(supabase, user_id)
        if init_sessions:
            latest = init_sessions[0]
            st.session_state.current_session_id = str(latest["id"])
            st.session_state.selected_saved_session_id = st.session_state.current_session_id
            st.session_state.session_title_saved = True
            st.session_state.chat_history = load_chat_history(supabase, st.session_state.current_session_id)
            st.session_state.processed_files = distinct_vector_file_names(
                supabase, st.session_state.current_session_id
            )

    saved_sessions = list_saved_sessions(supabase, user_id)
    session_options: List[str] = []
    option_to_id: Dict[str, str] = {}
    for s in saved_sessions:
        title = s.get("title") or "제목 없음"
        created_at = s.get("created_at")
        date_str = str(created_at)[:10] if created_at else ""
        option = f"{title} ({date_str})" if date_str else f"{title}"
        session_options.append(option)
        option_to_id[option] = str(s["id"])

    st.sidebar.markdown("## 세션 선택")
    if session_options:
        default_idx = 0
        if st.session_state.current_session_id in option_to_id.values():
            for i, opt in enumerate(session_options):
                if option_to_id[opt] == st.session_state.current_session_id:
                    default_idx = i
                    break

        selected_option = st.sidebar.selectbox(
            "세션",
            session_options,
            index=default_idx,
            label_visibility="collapsed",
        )
        selected_saved_session_id = option_to_id[selected_option]

        if selected_saved_session_id != st.session_state.current_session_id:
            st.session_state.current_session_id = selected_saved_session_id
            st.session_state.selected_saved_session_id = selected_saved_session_id
            st.session_state.session_title_saved = True
            st.session_state.chat_history = load_chat_history(supabase, selected_saved_session_id)
            st.session_state.processed_files = distinct_vector_file_names(supabase, selected_saved_session_id)
    else:
        st.sidebar.caption("저장된 세션이 없습니다. 새 세션이 생성됩니다.")

    ensure_session_row(supabase, st.session_state.current_session_id, user_id)

    st.sidebar.markdown("## 세션 관리")

    def _handle_save_session() -> None:
        try:
            uid = _current_user_id(supabase)
            if not uid:
                return
            if st.session_state.session_title_saved:
                st.sidebar.info("이미 저장된 세션입니다.")
                return
            history = st.session_state.chat_history
            first_q = next((m.get("content") for m in history if m.get("role") == "user" and m.get("content")), None)
            first_a = None
            if first_q is not None:
                seen_first_q = False
                for m in history:
                    if m.get("role") == "user":
                        if not seen_first_q:
                            seen_first_q = True
                            continue
                    if seen_first_q and m.get("role") == "assistant":
                        first_a = m.get("content")
                        break
            if not first_q or not first_a:
                st.sidebar.warning("첫 번째 질문/답변이 있어야 세션 제목을 생성할 수 있습니다.")
                return
            err = _openai_key_missing_message(openai_key)
            if err:
                st.sidebar.warning(err)
                return
            llm = get_llm(model_name=model_name)
            title = generate_session_title(llm, first_question=str(first_q), first_answer=str(first_a))
            insert_session_row(supabase, st.session_state.current_session_id, title, uid)
            st.session_state.session_title_saved = True
            st.sidebar.success(f"세션 저장 완료: {title}")
        except Exception as e:
            LOGGER.exception("세션 저장 실패")
            st.sidebar.error(f"세션 저장 실패: {e}")

    def _handle_load_session() -> None:
        uid = _current_user_id(supabase)
        if not uid or not saved_sessions:
            return
        current_id = st.session_state.current_session_id
        if current_id:
            st.session_state.session_title_saved = session_exists(supabase, current_id, uid)
            st.session_state.chat_history = load_chat_history(supabase, current_id)
            st.session_state.processed_files = distinct_vector_file_names(supabase, current_id)

    def _handle_delete_session() -> None:
        try:
            current_id = st.session_state.current_session_id
            if not current_id:
                return
            delete_session_everything(supabase, current_id)
            st.session_state.chat_history = []
            st.session_state.processed_files = []
            st.session_state.current_session_id = str(uuid.uuid4())
            st.session_state.session_title_saved = False
            st.session_state.selected_saved_session_id = None
            st.session_state.vectordb_files_cache = []
            st.sidebar.success("세션 삭제 완료")
        except Exception as e:
            LOGGER.exception("세션 삭제 실패")
            st.sidebar.error(f"세션 삭제 실패: {e}")

    def _handle_reset_screen() -> None:
        st.session_state.chat_history = []
        st.session_state.processed_files = []
        st.session_state.current_session_id = str(uuid.uuid4())
        st.session_state.session_title_saved = False
        st.session_state.selected_saved_session_id = None
        st.session_state.vectordb_files_cache = []

    def _handle_show_vectordb() -> None:
        try:
            files = distinct_vector_file_names(supabase, st.session_state.current_session_id)
            st.session_state.vectordb_files_cache = files
        except Exception as e:
            LOGGER.exception("vectordb 조회 실패")
            st.session_state.vectordb_files_cache = [f"오류: {e}"]

    c_save, c_load, c_delete = st.sidebar.columns(3)
    with c_save:
        st.button("세션저장", type="primary", on_click=_handle_save_session, use_container_width=True)
    with c_load:
        st.button("세션로드", type="primary", on_click=_handle_load_session, use_container_width=True)
    with c_delete:
        st.button("세션삭제", type="primary", on_click=_handle_delete_session, use_container_width=True)

    st.sidebar.button("화면초기화", on_click=_handle_reset_screen, type="primary", use_container_width=True)

    st.sidebar.markdown("## vectordb")
    if st.sidebar.button("vectordb", type="primary", use_container_width=True):
        _handle_show_vectordb()
    if st.session_state.vectordb_files_cache:
        for n in st.session_state.vectordb_files_cache:
            st.sidebar.text(f"- {n}")

    st.sidebar.markdown("## PDF 파일 업로드")
    uploaded = st.sidebar.file_uploader(
        "PDF 업로드",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if st.sidebar.button("파일 처리하기", type="primary"):
        if not openai_key.strip():
            st.sidebar.error("PDF 처리를 위해 OpenAI API 키(임베딩)가 필요합니다.")
        else:
            try:
                process_pdfs_to_supabase_vectors(
                    supabase=supabase,
                    uploaded_files=uploaded or [],
                    session_id=st.session_state.current_session_id,
                    user_id=user_id,
                )
                st.sidebar.success("PDF 처리 완료(벡터 DB 저장).")
            except Exception as e:
                LOGGER.exception("PDF 처리 실패")
                st.sidebar.error(f"파일 처리 중 오류: {e}")

    if st.session_state.processed_files:
        st.sidebar.text("처리된 파일:")
        for n in st.session_state.processed_files:
            st.sidebar.text(f"- {n}")

    st.sidebar.markdown("---")
    st.sidebar.text(f"현재 세션 ID: {st.session_state.current_session_id}")
    st.sidebar.text(f"세션 저장 상태: {'저장됨' if st.session_state.session_title_saved else '미저장'}")

    for m in st.session_state.chat_history:
        role = m.get("role", "")
        content = m.get("content", "")
        if role == "user":
            st.markdown(
                f"<div class='chat-bubble chat-user'><div class='chat-role'>사용자</div>{content}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='chat-bubble chat-assistant'><div class='chat-role'>도우미</div>{content}</div>",
                unsafe_allow_html=True,
            )

    question = st.chat_input("질문을 입력해 주세요.")
    if not question:
        return

    err = _openai_key_missing_message(openai_key)
    if err:
        st.error(err)
        st.stop()

    if not openai_key.strip():
        st.error("질문 검색(임베딩)에 OpenAI API 키가 필요합니다.")
        st.stop()

    question_clean = remove_separators(question)
    st.session_state.chat_history.append({"role": "user", "content": question_clean})

    try:
        _exec_supabase(
            lambda: supabase.table("chat_messages")
            .insert(
                {
                    "session_id": st.session_state.current_session_id,
                    "role": "user",
                    "content": question_clean,
                }
            )
            .execute()
        )
    except SupabaseTablesMissingError:
        raise
    except Exception as e:
        LOGGER.exception("사용자 메시지 저장 실패")
        st.error(f"메시지 저장 실패: {e}")

    st.markdown(
        f"<div class='chat-bubble chat-user'><div class='chat-role'>사용자</div>{question_clean}</div>",
        unsafe_allow_html=True,
    )

    try:
        llm = get_llm(model_name=model_name)
        answer_ph = st.empty()
        base_answer = rag_answer(
            supabase=supabase,
            llm=llm,
            question=question_clean,
            session_id=st.session_state.current_session_id,
            conversation_history=st.session_state.chat_history,
            placeholder=answer_ph,
        )
        followups = _build_followups(llm, user_question=question_clean, assistant_answer=base_answer)
        final_answer = base_answer
        if followups:
            final_answer = (
                f"{remove_separators(base_answer)}\n\n"
                "### 💡 다음에 물어볼 수 있는 질문들\n"
                + "\n".join([f"{i+1}. {q}" for i, q in enumerate(followups)])
            )
        final_answer = remove_separators(final_answer)
        answer_ph.markdown(
            f"<div class='chat-bubble chat-assistant'><div class='chat-role'>도우미</div>{final_answer}</div>",
            unsafe_allow_html=True,
        )
        st.session_state.chat_history.append({"role": "assistant", "content": final_answer})

        _exec_supabase(
            lambda: supabase.table("chat_messages")
            .insert(
                {
                    "session_id": st.session_state.current_session_id,
                    "role": "assistant",
                    "content": final_answer,
                }
            )
            .execute()
        )

        uid = _current_user_id(supabase)
        if uid and not st.session_state.session_title_saved:
            title = generate_session_title(llm, first_question=question_clean, first_answer=base_answer)
            insert_session_row(supabase, st.session_state.current_session_id, title, uid)
            st.session_state.session_title_saved = True

    except SupabaseTablesMissingError:
        raise
    except Exception as e:
        LOGGER.exception("Answer generation failed")
        err = remove_separators(f"### 오류\n죄송합니다. 답변 생성 중 문제가 발생했습니다.\n\n### 안내\n{e}")
        st.session_state.chat_history.append({"role": "assistant", "content": err})
        try:
            _exec_supabase(
                lambda: supabase.table("chat_messages")
                .insert(
                    {
                        "session_id": st.session_state.current_session_id,
                        "role": "assistant",
                        "content": err,
                    }
                )
                .execute()
            )
        except Exception:
            pass
        st.markdown(
            f"<div class='chat-bubble chat-assistant'><div class='chat-role'>도우미</div>{err}</div>",
            unsafe_allow_html=True,
        )


try:
    main()
except SupabaseTablesMissingError as e:
    st.markdown("### Supabase DB 설정이 필요합니다")
    st.markdown(str(e))
