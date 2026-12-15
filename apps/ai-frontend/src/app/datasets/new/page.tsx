import { redirect } from "next/navigation";

export const dynamic = "force-dynamic";

export default function NewDatasetPage() {
  redirect("/datasets?generate=1");
}
