import { streamUpload } from "@/lib/server/streamUpload";

/** Tải gói eval lên: body zip chuyển thẳng sang backend theo dòng (rewrite /api chỉ giữ 10 MB đầu). */
export const dynamic = "force-dynamic";

export async function POST(request: Request): Promise<Response> {
  return streamUpload(request, "/api/eval-runs/upload");
}
