import { PageHeader } from "@/components/app";

import { RobotUploadForm } from "./RobotUploadForm";

/** Thêm robot từ gói mô tả (URDF + mesh, USD nếu có). */
export default function NewRobotPage() {
  return (
    <section>
      <PageHeader
        title="Thêm robot"
        subtitle="Tải lên gói mô tả robot; app giải nén vào design/, kiểm URDF và hiện mô hình 3D."
        crumbs={[{ label: "Robot", href: "/robots" }, { label: "Thêm robot" }]}
      />
      <RobotUploadForm />
    </section>
  );
}
