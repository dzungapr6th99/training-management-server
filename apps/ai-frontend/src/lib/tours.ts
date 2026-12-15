/**
 * Tour từng màn: lần đầu vào một màn, vùng sáng chỉ lần lượt 2–4 component, mỗi bước một câu.
 * `target` khớp thuộc tính `data-tour` trên trang; bước nào không tìm thấy component (danh sách rỗng, không đủ quyền,
 * panel Copilot đang mở) thì tự bỏ qua. Màn không có trong bảng thì nút (?) mở trang Hướng dẫn.
 */
export type TourStep = { target: string; title: string; text: string };

export const TOURS: Record<string, TourStep[]> = {
  "/": [
    {
      target: "inbox",
      title: "Việc cần bạn",
      text: "Lượt lỗi, checkpoint chờ duyệt và kết quả mới gom ở đây. Bấm một dòng để mở, bấm × để bỏ qua.",
    },
    {
      target: "start",
      title: "Bắt đầu việc mới",
      text: "Gõ điều bạn muốn hoặc chọn Huấn luyện / Kiểm tra. Copilot mở form và điền sẵn cho bạn.",
    },
    {
      target: "queue",
      title: "Hàng chờ",
      text: "Job đang chạy hoặc chờ GPU runner. Mở ra xem tiến độ mà không rời trang.",
    },
    {
      target: "copilot",
      title: "AI Copilot",
      text: "Hỏi bằng tiếng Việt ở bất kỳ màn nào. Nút (?) bên cạnh mở lại hướng dẫn của màn đang xem.",
    },
  ],
  "/models": [
    {
      target: "list",
      title: "Dòng huấn luyện",
      text: "Mỗi thẻ là một dòng huấn luyện cùng các checkpoint của nó. Bấm để xem chi tiết và lịch sử.",
    },
    {
      target: "actions",
      title: "Huấn luyện mới",
      text: "Chọn robot, dataset và model rồi gửi job lên GPU runner.",
    },
  ],
  "/datasets": [
    {
      target: "actions",
      title: "Thêm dataset",
      text: "Tải lên, nhập từ Hugging Face hoặc sinh dataset mới trong mô phỏng.",
    },
    {
      target: "list",
      title: "Danh sách dataset",
      text: "Bấm một dataset để xem episode mẫu và kết quả kiểm tra.",
    },
  ],
  "/validate": [
    {
      target: "flow",
      title: "5 bước kiểm tra",
      text: "Mỗi checkpoint đi qua Static → Noise Dev → Jetson → Final Test → Duyệt trước khi lên robot thật.",
    },
    {
      target: "list",
      title: "Từng lượt",
      text: "Mỗi dòng là một lượt; đường 5 nút cho biết lượt đang dừng ở bước nào. Đỏ là trượt, chấm chạy là đang chạy.",
    },
    {
      target: "actions",
      title: "Chạy pipeline",
      text: "Chọn checkpoint để bắt đầu một lượt kiểm tra mới.",
    },
  ],
  "/compare": [
    {
      target: "switch",
      title: "Chọn tác vụ",
      text: "Chỉ so các checkpoint chạy trên cùng một tác vụ và cùng bộ thử.",
    },
    {
      target: "chart",
      title: "Biên Pareto",
      text: "Trục dọc là độ tin cậy, trục ngang là độ trễ hoặc VRAM. Checkpoint trên biên không bị checkpoint nào vượt cả hai mặt.",
    },
    {
      target: "list",
      title: "Bảng so sánh",
      text: "Số đo của từng checkpoint, kèm nhãn Đề xuất và lối đi tiếp sang Final Test.",
    },
  ],
  "/review": [
    {
      target: "filter",
      title: "Lọc theo trạng thái",
      text: "Xem checkpoint sẵn sàng duyệt, đang kiểm tra hoặc đã có quyết định.",
    },
    {
      target: "list",
      title: "Hàng chờ duyệt",
      text: "Bấm một checkpoint để xem bằng chứng của từng bước và ra quyết định.",
    },
  ],
  "/tasks": [
    { target: "list", title: "Tác vụ", text: "Mỗi tác vụ là một bài gắp cùng các level độ khó." },
    { target: "actions", title: "Thêm tác vụ", text: "Khai tác vụ mới cho một robot đã có." },
  ],
  "/scenarios": [
    {
      target: "list",
      title: "Bộ kịch bản",
      text: "Các bộ cảnh thử theo robot và tác vụ, chia dev để phát triển và test cho Final Test.",
    },
    {
      target: "actions",
      title: "Thêm kịch bản",
      text: "Sinh bộ cảnh nhiễu mới hoặc nhập từ Hugging Face.",
    },
  ],
  "/robots": [
    {
      target: "list",
      title: "Robot",
      text: "Hồ sơ robot với URDF và USD; nhãn cho biết robot đã sẵn sàng cho mô phỏng chưa.",
    },
    {
      target: "actions",
      title: "Thêm robot",
      text: "Tải gói URDF lên hoặc nhập từ một kho Hugging Face theo mẫu chuẩn.",
    },
  ],
  "/runners": [
    {
      target: "list",
      title: "GPU Runner",
      text: "Máy GPU gắn với tài khoản của bạn, trạng thái và job đang nhận.",
    },
    {
      target: "guide",
      title: "Nối máy mới",
      text: "Làm theo hướng dẫn để cài runner trên máy có GPU của bạn.",
    },
  ],
};

export function tourFor(pathname: string): TourStep[] | null {
  const key = pathname.length > 1 ? pathname.replace(/\/+$/, "") : pathname;
  return TOURS[key] ?? null;
}

const PREFIX = "gt-tour:v1";

export function tourSeenKey(user: string | null | undefined, pathname: string): string {
  return `${PREFIX}:${user || "anon"}:${pathname}`;
}

/** Đã từng có người bấm Bỏ qua ở máy này: chỉ nhắc nút (?) một lần. */
export const TOUR_HINT_KEY = `${PREFIX}:hinted`;
