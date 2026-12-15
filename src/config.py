from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    app_name: str = "AI20K Agent"
    app_env: Literal["development", "production", "test"] = "development"
    # Bản demo: tắt các tính năng tạo mới (thêm tác vụ, sinh / tải dataset). Tách khỏi app_env: demo có thể chạy như
    # production mà vẫn cần tắt các tính năng này. Backend chặn (403), giao diện làm mờ nút.
    demo_mode: bool = False
    # Bản demo: mỗi job dùng GPU chạy tối đa chừng này phút rồi tự dừng; form chỉ cho các lựa chọn nhẹ.
    demo_gpu_minutes: int = Field(default=60, ge=1, le=24 * 60)
    demo_max_gpu_jobs: int = Field(default=5, ge=1)
    app_port: int = Field(default=8000, ge=1, le=65535)
    app_host: str = "0.0.0.0"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    cors_origins: str = "http://localhost:3000"

    # LLM — cascade router: mỗi task type một model (bài học cost-management:
    # không đốt model mạnh cho việc classify). Judge PHẢI khác model generator
    # để tránh self-preference bias (bài học team 002 — eval judge riêng).
    llm_provider: Literal["openai", "ollama", "gemini", "google", "openrouter"] = "openai"
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen2.5:1.5b"  # model mặc định khi LLM_PROVIDER=ollama (chỉ cần đổi 1 dòng LLM_PROVIDER để toggle)
    ollama_fallback_model: str = ""  # nếu đặt (hoặc dùng ollama_model), API lỗi sau retry sẽ fallback sang Ollama local
    llm_max_retries: int = Field(default=3, ge=1, le=10)
    # Gemini qua endpoint tương thích OpenAI của Google (không cần thêm thư viện). Key đọc từ GEMINI_API_KEY hoặc GOOGLE_API_KEY.
    gemini_api_key: str = Field(default="", validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"))
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    # OpenRouter (endpoint tương thích OpenAI, trả theo lượng dùng, không giới hạn lượt/ngày như free tier Gemini).
    # MODEL_* đặt tên model kiểu OpenRouter, vd. `google/gemini-3.1-flash-lite`. Key đọc từ OPENROUTER_API_KEY.
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = ""  # nếu đặt (vd. meta-llama/llama-3.3-70b-instruct:free), dùng chung khi LLM_PROVIDER=openrouter
    # Free tier Gemini hay quá tải (503): client tự thử lại kèm chờ nên một câu có lúc treo ~2 phút. Giới hạn mỗi lần gọi
    # và số lần thử lại để copilot báo lỗi rõ thay vì im lặng (áp cho provider gemini và openrouter).
    gemini_timeout_s: float = Field(default=25.0, gt=0)
    gemini_max_retries: int = Field(default=1, ge=0)
    # Trần token đầu ra mỗi lần gọi (gemini / openrouter): model lặp chữ thì dừng ở đây thay vì đốt tới 65k token.
    # Câu trả lời dài nhất của copilot (thẻ đề xuất lọc DR) chưa tới 1 000 token.
    llm_max_tokens: int = Field(default=4096, ge=256)
    openai_api_key: str = ""
    model_name: str = "gpt-4o"  # legacy alias cho model_generate
    model_classify: str = "gpt-4o-mini"  # cheap: classify / route / quyết định tool
    model_generate: str = "gpt-4o"  # strong: sinh câu trả lời cuối
    model_judge: str = "gpt-4o-mini"  # judge: khác model_generate mặc định
    llm_temperature: float = Field(default=0.7, ge=0.0, le=2.0)

    # Agent loop — escape hatch chống loop vô hạn (bài học team 011:
    # luôn phải có một đường tới END dù LLM cứ đòi gọi tool mãi)
    agent_max_iterations: int = Field(default=8, ge=1, le=50)

    # Vector Store
    chroma_persist_dir: str = "./data/chroma"

    # Thư mục gốc duy nhất chứa toàn bộ dữ liệu Studio (vd. ./data hoặc /var/data trên Render).
    # Khi đặt STUDIO_HOME, mọi đường dẫn dưới đây tự suy ra nếu không ghi đè riêng:
    #   studio.db, review.db, access.db, accounts.db, runners.db, design/ (robot assets), studio/ (data root).
    studio_home: str | None = None
    # Training app (ADR-012, specs/001-copy-training-backend): người cài phải điền (hoặc đặt STUDIO_HOME), không
    # fallback về backend cũ. Thiếu thì route Training trả 503 nêu tên biến; app vẫn khởi động.
    # DB riêng của backend mới (KHÔNG trỏ vào apps/Training-Management-Server/backend/data/studio.db).
    studio_db_path: str | None = None
    # Mốc gốc dữ liệu (thay ROOT cũ): chứa datasets/lerobot, outputs, results, logs, models.
    studio_data_root: str | None = None
    # Mốc assets: thư mục CHỨA design/ (thay REPO cũ), không phải chính design/.
    studio_assets_root: str | None = None
    # Python của môi trường train; chỉ cần khi chạy job train.
    studio_train_python: str | None = None
    # Trần số bước / batch của job train: cùng tên biến và mặc định với backend cũ (Dũng, PR #27), để hai nơi không lệch.
    studio_train_max_steps: int = Field(default=200_000, ge=1)
    studio_train_max_batch: int = Field(default=64, ge=1)
    # Tham số chạy job train cho máy chủ của lab (cùng tên biến, cùng mặc định với backend cũ): số tiến trình đọc dữ liệu,
    # thiết bị của ACT (cuda, cuda:1, cpu...), GPU trống tối thiểu để chạy job GPU.
    studio_train_num_workers: int = Field(default=4, ge=0)
    studio_policy_device: str = Field(default="cuda", pattern=r"^(cuda(:\d+)?|cpu|mps)$")
    studio_gpu_min_free_gib: float = Field(default=4.0, ge=0)
    # Số job GPU chạy song song tối đa: None = mặc định theo số GPU phát hiện được; đặt 1 = một worker tuần tự như bản cũ.
    studio_max_parallel_jobs: int | None = Field(default=None, ge=1)
    # Python có lerobot + timm + gói `turbovla` (H-EmbodVis/TurboVLA). Để trống: web vẫn hiện TurboVLA nhưng job train
    # TurboVLA trả lý do. Encoder nền đặt ở <STUDIO_DATA_ROOT>/models/turbovla (bert-base-uncased, dinov3-vitb16-...).
    studio_turbovla_python: str | None = None
    studio_colab_token: str = ""
    # Seed đầu của bộ test mà lab chạy (test sim, kiểm tra độ bền, kiểm tra trên thiết bị), ADR-015. Để trống: 100 000, bộ test
    # công khai mà kỹ sư cũng chạy được ở máy mình. Server của lab đặt một số riêng ≥ 100 000 và đổi mỗi vòng nộp, để không ai
    # chọn checkpoint theo đúng bài test của lab. Phải ≥ 100 000: dưới đó là dải train (0–39 999) và validation (50 000–99 999).
    studio_test_seed_base: int | None = Field(default=None, ge=100_000)

    @field_validator("studio_test_seed_base", "studio_max_parallel_jobs", mode="before")
    @classmethod
    def _blank_seed_is_unset(cls, v):
        """Biến số nguyên tuỳ chọn để trống trong .env (như .env.example) nghĩa là chưa đặt, không phải lỗi."""
        return None if isinstance(v, str) and not v.strip() else v
    # Chạy thử ước lượng GPU-giờ trước train thật (spec 002, constitution I: ≤ 24 GPU-giờ mỗi checkpoint). Số mặc định
    # là đề xuất theo đo sơ bộ 18/11, chốt sau khi đo trên máy GPU thật. Tắt thì job chạy như backend cũ.
    studio_preflight_enabled: bool = True
    studio_preflight_steps: int = Field(default=30, ge=2)
    studio_preflight_skip: int = Field(default=10, ge=0)
    studio_preflight_safety: float = Field(default=1.3, ge=1.0)
    studio_gpu_hours_budget: float = Field(default=24.0, gt=0)
    studio_gpu_cost_per_hour: float | None = Field(default=None, gt=0)
    studio_preflight_timeout_s: float = Field(default=600.0, gt=0)
    # Đánh giá theo protocol nhiễu (spec 003). Python của Isaac Sim (python.bat / python.sh) chạy sim; thư mục script sim
    # (mặc định apps/Training-Management-Server/scripts trong repo); thư mục protocol (mặc định eval_protocols/).
    studio_isaac_python: str | None = None
    studio_sim_scripts_dir: str | None = None
    studio_eval_protocols_dir: str | None = None
    # Minimum DR-axis separation when extending on the same saved layout (0-100 scale).
    studio_eval_min_dr_delta: float = Field(default=5.0, gt=0, le=100)
    # Chạy cả luồng từ web (spec 005). Máy này là server của lab (`lab`: kết quả dùng để duyệt) hay máy của engineer
    # (`local`: sàng lọc). Jetson cho cổng 2 là tùy chọn: thiếu STUDIO_JETSON_HOST thì bước cổng 2 hiện "bỏ qua: máy này không
    # có thiết bị". Khóa SSH chỉ là đường dẫn file trên máy chủ, không lưu trong DB, không nhập trên web.
    studio_instance_role: Literal["lab", "local"] = "lab"
    studio_jetson_host: str | None = None
    studio_jetson_user: str | None = None
    studio_jetson_identity_file: str | None = None
    studio_jetson_agent_url: str | None = None  # http://<jetson>:3000/backend/api/vla (qua proxy của frontend Jetson)
    studio_jetson_device_label: str | None = None  # vd. "Jetson AGX Orin 32 GB (30 W)", ghi vào kết quả cổng 2
    studio_submission_max_mb: int = 4096  # gói sàng lọc nộp lên lab (checkpoint SmolVLA ~1 GB)
    studio_ros_distro: str = "jazzy"  # ROS 2 đi kèm Isaac Sim (exts/isaacsim.ros2.core/<distro>) cho sim cổng 2
    # Quyết định duyệt của Reviewer (roadmap D3, Khoa): SQLite riêng, vì DB chỉ mục được lập lại khi reindex.
    review_db_path: str | None = None

    # Đăng nhập (FR7). `dev`: vai trò lấy từ header X-Role do công tắc trên giao diện gửi, KHÔNG phải bảo mật, chỉ dùng
    # trong máy / LAN. `cloudflare`: app chạy sau Cloudflare Tunnel + Access; mọi lệnh ghi phải có JWT của Access
    # (header Cf-Access-Jwt-Assertion, kiểm chữ ký, aud, iss, hạn), vai trò lấy theo email: có trong REVIEWER_EMAILS thì
    # là Người duyệt, còn lại là Kỹ sư. Thiếu cấu hình ở chế độ cloudflare thì app không khởi động (đóng khi lỗi).
    auth_mode: Literal["dev", "cloudflare", "fixed", "otp"] = "dev"
    cf_access_team_domain: str | None = None  # vd. nhom.cloudflareaccess.com
    cf_access_aud: str | None = None  # Application Audience (AUD) Tag của app trong Cloudflare Access
    reviewer_emails: str = ""  # email người duyệt, cách nhau bởi dấu phẩy
    admin_emails: str = ""  # admin của lab (spec 006): đổi chủ, sửa / hủy mọi thứ; cách nhau bởi dấu phẩy
    # Chế độ otp: đăng nhập bằng mã OTP gửi qua email (tự tạo tài khoản khi chưa có).
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_user: str | None = None
    smtp_password: str | None = None
    smtp_from: str | None = None
    smtp_use_tls: bool = True
    auth_otp_ttl_seconds: int = 600
    auth_otp_dev_echo: bool = False
    # Neon Postgres (pooled cho runtime queries, unpooled cho DDL/migrations)
    database_url: str | None = None
    database_url_unpooled: str | None = None
    # Đồng bộ file kết quả (screening shelf, tóm tắt run train) qua Neon, giây giữa hai lượt; 0 = tắt. Chỉ chạy khi có
    # DATABASE_URL và STUDIO_DATA_ROOT (src/services/result_sync.py).
    result_sync_seconds: int = Field(default=900, ge=0)
    # Kiểm tra tĩnh tải file nhỏ (config, bộ chuẩn hóa, meta/stats.json) của checkpoint chỉ có trên Hugging Face, ở đúng
    # commit đã ghim; tắt thì các mục cần file của checkpoint `hf:` bị bỏ qua như trước.
    hf_small_files: bool = True
    # Người dùng phổ thông (ADR-027): tài khoản OTP mới tự vào nhóm này (rỗng = không, tài khoản mới là khách như cũ).
    # Hạn mức chỉ áp với tài khoản chỉ thuộc nhóm này (không thuộc nhóm lab nào, không phải admin).
    public_group: str = "public"
    public_gpu_hours_per_month: float = Field(default=2.0, ge=0)
    public_max_active_jobs: int = Field(default=1, ge=0)
    public_quota_watch: bool = True  # luồng đo chi phí trong lúc chạy (src/services/quota_watch.py)
    # Hugging Face Hub (mô tả robot kéo lúc startup & đẩy lên khi user upload)
    hf_token: str | None = None
    hf_robots_repo: str | None = None
    # Chế độ fixed: 2 tài khoản cố định (1 kỹ sư, 1 người duyệt) khi mở app qua tunnel công khai không dùng Cloudflare Access.
    auth_engineer_username: str = "engineer"
    auth_engineer_password: str = ""
    auth_reviewer_username: str = "reviewer"
    auth_reviewer_password: str = ""
    auth_admin_username: str = "admin"
    auth_admin_password: str = ""
    auth_session_secret: str = ""
    # Khóa Fernet mã hóa token Hugging Face người dùng tự đặt; trống thì suy ra từ AUTH_SESSION_SECRET.
    secret_encryption_key: str | None = None
    auth_session_ttl_seconds: int = Field(default=7 * 24 * 3600, ge=60)
    # Quyền sở hữu + nhật ký thao tác (spec 006), SQLite riêng (không thêm bảng vào DB chỉ mục). Bỏ trống: access.db cạnh
    # STUDIO_DB_PATH, để mọi backend dùng chung DB chỉ mục cũng dùng chung chủ và nhật ký.
    access_db_path: str | None = None

    def _home(self) -> Path | None:
        return Path(self.studio_home.strip()) if self.studio_home and self.studio_home.strip() else None

    def resolved_studio_db_path(self) -> str | None:
        if self.studio_db_path and self.studio_db_path.strip():
            return self.studio_db_path.strip()
        h = self._home()
        return str(h / "studio.db") if h is not None else None

    def resolved_studio_data_root(self) -> str | None:
        if self.studio_data_root and self.studio_data_root.strip():
            return self.studio_data_root.strip()
        h = self._home()
        return str(h / "studio") if h is not None else None

    def resolved_studio_assets_root(self) -> str | None:
        if self.studio_assets_root and self.studio_assets_root.strip():
            return self.studio_assets_root.strip()
        h = self._home()
        return str(h) if h is not None else None

    def resolved_review_db_path(self) -> str:
        if self.review_db_path and self.review_db_path.strip():
            return self.review_db_path.strip()
        h = self._home()
        return str(h / "review.db") if h is not None else "./data/review.db"

    def resolved_access_db_path(self) -> Path:
        if self.access_db_path and self.access_db_path.strip():
            return Path(self.access_db_path.strip())
        h = self._home()
        if h is not None:
            return h / "access.db"
        db = self.resolved_studio_db_path()
        return Path(db).parent / "access.db" if db else Path("./data/access.db")


@lru_cache
def get_settings() -> Settings:
    return Settings()
