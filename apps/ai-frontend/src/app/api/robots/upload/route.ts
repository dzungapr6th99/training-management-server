import { streamUpload } from "@/lib/server/streamUpload";

/** Thêm robot từ gói mô tả: body (zip / .urdf) chuyển thẳng sang backend theo dòng (rewrite /api chỉ giữ 10 MB đầu). */
export const dynamic = "force-dynamic";

export async function POST(request: Request): Promise<Response> {
  return streamUpload(request, "/api/robots/upload");
}
