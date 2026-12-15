import { streamUpload } from "@/lib/server/streamUpload";

export function PUT(request: Request) {
  return streamUpload(request, "/api/foundation-models/groot");
}
