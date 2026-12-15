import { Notice, PageHeader } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import { DEMO_OFF, isDemo } from "@/lib/features";

import { EvalUploadForm } from "./EvalUploadForm";

/** Tải gói eval lên, kèm quy định gói (lấy từ backend, cùng luật với bộ kiểm). */
export const dynamic = "force-dynamic";

const PACK = `python eval_package.py pack --results run.jsonl --captures run.captures --script my_eval.py --name my-eval --profile my-policy --version v1 --out my-eval.zip
python eval_package.py check my-eval.zip`;

export default async function EvalUploadPage() {
  const demo = await isDemo();
  const { data: rules, error } = await api.GET("/api/eval-runs/rules").catch(() => ({
    data: undefined,
    error: { detail: "Không kết nối được backend" },
  }));
  return (
    <section>
      <PageHeader
        title="Tải eval lên"
        subtitle="Script eval chạy ở máy bạn; app nhận kết quả khi gói đạt đủ quy định."
        crumbs={[{ label: "Quản lý eval", href: "/evals/manage" }, { label: "Tải eval lên" }]}
      />
      {demo ? <Notice tone="warn">{DEMO_OFF}.</Notice> : <EvalUploadForm />}
      {error ? <Notice tone="error">{errorMessage(error)}</Notice> : null}
      {rules ? (
        <div className="mt-6 grid max-w-4xl gap-4 text-sm">
          <h2 className="text-base font-semibold">Quy định gói eval ({rules.schema_id})</h2>
          <ul className="list-disc space-y-1 pl-5">
            <li>
              Zip gồm <code>eval.json</code>, <code>results.jsonl</code>, <code>captures/*.mp4</code>,{" "}
              <code>script/</code>. Script chỉ lưu để xem lại, server không chạy.
            </li>
            <li>
              Mỗi ca có lỗi có một video H.264 riêng, quay từ đầu ca đến ít nhất {rules.post_fail_s} giây sau lỗi.
            </li>
            <li>
              Mỗi lỗi ghi loại lỗi (<code>fc</code>), bước lỗi (<code>fail_step</code>), nguyên nhân (<code>cause</code>)
              và thời điểm tính từ đầu ca (<code>fail_t_s</code>; lỗi phụ là <code>t_s</code>).
            </li>
            <li>
              <code>eval.json</code> khai tiêu chí chính và phụ. Hỏng tiêu chí chính là không đạt; hỏng tiêu chí phụ ghi
              vào <code>secondary</code> của ca, ca vẫn có thể đạt.
            </li>
            <li>Sai một điều thì cả gói bị từ chối, kèm danh sách lỗi theo từng ca.</li>
          </ul>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Tiêu chí</th>
                  <th>Mã</th>
                  <th>Loại lỗi làm hỏng nó</th>
                </tr>
              </thead>
              <tbody>
                {rules.criteria.map((c) => (
                  <tr key={c.code}>
                    <td>{c.name}</td>
                    <td className="mono">{c.code}</td>
                    <td>
                      {c.failure_classes
                        .map((f) => `${f} ${rules.failure_classes.find((x) => x.code === f)?.name ?? ""}`)
                        .join("; ")}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p>
            Bước lỗi:{" "}
            {rules.steps.map((s, i) => (
              <span key={s.code}>
                {i > 0 ? ", " : ""}
                <code>{s.code}</code> ({s.name})
              </span>
            ))}
            .
          </p>
          <div>
            <p className="mb-1">
              Trong <code>apps/Training-Management-Server/scripts</code>: <code>eval_capture.py</code> quay ca lỗi cho
              script của bạn, <code>eval_package.py</code> đóng gói và kiểm trước khi tải lên.
            </p>
            <pre className="overflow-x-auto rounded border bg-muted p-3 text-xs">{PACK}</pre>
          </div>
        </div>
      ) : null}
    </section>
  );
}
