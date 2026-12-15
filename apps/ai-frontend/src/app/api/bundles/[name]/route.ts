import { streamUpload } from "@/lib/server/streamUpload";

export async function PUT(request: Request, context: { params: Promise<{ name: string }> }) {
  const { name } = await context.params;
  return streamUpload(request, `/api/bundles/${encodeURIComponent(name)}`);
}

export const DELETE = PUT;
