import React from 'react'
import { api, bytes, useApi } from './api.js'
import { Field, Modal, wide } from './forms.jsx'
import { Badge } from './ui.jsx'

function slugifyId(raw) {
  const s = String(raw || 'vla-policy')
    .replace(/^studio_/, '')
    .replace(/[^A-Za-z0-9_-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 48)
  return s || 'vla-policy'
}

export default function ExportBundleModal({ model, onClose }) {
  const bundles = useApi('/bundles')
  const tc = useApi('/train-configs')
  const dsList = useApi('/datasets?include_old=true')

  const gpus = tc.data?.gpus || []
  const stepStr = model?.checkpoint || String(model?.id || '').split('/')[1] || 'final'
  const runPart = model?.run_id || String(model?.id || '').split('/')[0] || 'model'

  const [bundleId, setBundleId] = React.useState(() => slugifyId(runPart))
  const [version, setVersion] = React.useState(() => (/^\d+$/.test(stepStr) ? `s${stepStr}` : slugifyId(stepStr)))
  const [robotId, setRobotId] = React.useState('yellowarm_orca_dual')
  const [simNs, setSimNs] = React.useState('yellowarm_sim')
  const [execSteps, setExecSteps] = React.useState(() => Math.min(16, model?.chunk_size || 40))
  const [cameras, setCameras] = React.useState(() => (model?.cameras?.length ? model.cameras.join(',') : 'camera1'))
  const [datasetId, setDatasetId] = React.useState(() => model?.dataset_id || '')
  const [gpuId, setGpuId] = React.useState('auto')
  const [overwrite, setOverwrite] = React.useState(false)

  const [jobId, setJobId] = React.useState(null)
  const [job, setJob] = React.useState(null)
  const [logs, setLogs] = React.useState([])
  const [busy, setBusy] = React.useState(false)
  const [err, setErr] = React.useState(null)

  React.useEffect(() => {
    if (!datasetId && model?.dataset_id) setDatasetId(model.dataset_id)
    else if (!datasetId && dsList.data?.length) setDatasetId(dsList.data[0].id)
  }, [model?.dataset_id, dsList.data?.length])

  const targetFile = `${bundleId.trim()}_${version.trim()}.zip`
  const existing = (bundles.data || []).find((b) => b.name === targetFile && b.valid)

  React.useEffect(() => {
    if (!jobId) return undefined
    let stop = false
    const poll = async () => {
      try {
        const [j, l] = await Promise.all([
          api(`/jobs/${jobId}`),
          api(`/jobs/${jobId}/log?tail=35`),
        ])
        if (stop) return
        setJob(j)
        setLogs(l.lines || [])
        if (j.status === 'succeeded') bundles.reload()
      } catch { /* ignore */ }
    }
    poll()
    const active = !job || job.status === 'queued' || job.status === 'running'
    if (!active) return undefined
    const t = setInterval(poll, 2000)
    return () => { stop = true; clearInterval(t) }
  }, [jobId, job?.status])

  const startExport = async () => {
    setErr(null)
    setBusy(true)
    try {
      const res = await api('/jobs/export-bundle', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model_id: model.id,
          bundle_id: bundleId.trim(),
          version: version.trim(),
          robot_id: robotId.trim(),
          sim_namespace: simNs.trim().replace(/^\//, ''),
          exec_steps: Number(execSteps) || 16,
          cameras: cameras.trim() || 'camera1',
          dataset_id: datasetId || null,
          gpu_id: gpuId,
          overwrite,
        }),
      })
      setJob(null)
      setLogs([])
      setJobId(res.id)
    } catch (e) {
      setErr(e.message)
    } finally {
      setBusy(false)
    }
  }

  const running = job && (job.status === 'queued' || job.status === 'running')
  const doneBundle = job?.status === 'succeeded' ? (job.result?.bundle || targetFile) : null

  return (
    <Modal title="Export Bundle cho Robot Agent Monitor" onClose={() => !running && onClose()} wide>
      <p className="muted small" style={{ marginTop: 0 }}>
        Chuyển đổi checkpoint <code>{model?.id}</code> sang chuẩn <b>VLA ONNX Bundle Schema 3 (<code>.zip</code>)</b> đúng định dạng đầu vào của <b>Robot-Agent-Monitor-Rust</b>: gồm <code>manifest.json</code> (tên/giới hạn khớp URDF, tần số <code>control_hz</code>, topic camera ROS 2, mã băm <code>sha256</code>), các đồ thị <code>.onnx</code> đã đối chiếu độ lệch với PyTorch, cùng <code>tokenizer.json</code> / <code>groot.json</code>.
      </p>

      {existing && !running && !doneBundle && (
        <div className="note ok" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, marginBottom: 12 }}>
          <span>
            Đã export sẵn bundle hợp lệ <code>{existing.name}</code> ({bytes(existing.size_bytes)} · <code>{existing.id}@{existing.version}</code>)!
          </span>
          <a className="btn primary sm" href={`/api/bundles/${encodeURIComponent(existing.name)}/download`} download>
            ⬇ Download Bundle ({bytes(existing.size_bytes)})
          </a>
        </div>
      )}

      {doneBundle && (
        <div className="note ok" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, marginBottom: 12 }}>
          <span>
            <b>✅ Export & kiểm chứng ONNX thành công!</b> File <code>{doneBundle}</code> {job?.result?.size_bytes ? `(${bytes(job.result.size_bytes)})` : ''} đã sẵn sàng.
          </span>
          <a className="btn primary" href={`/api/bundles/${encodeURIComponent(doneBundle)}/download`} download>
            ⬇ Download Bundle (.zip)
          </a>
        </div>
      )}

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
        <Field label="Profile ID trên Robot Agent" required hint="Định danh model trên Jetson (chữ, số, _, -).">
          <input value={bundleId} disabled={running} onChange={(e) => setBundleId(e.target.value)} style={wide} />
        </Field>
        <Field label="Version" required hint="Phiên bản (vd: s10000, 2026-12-01-r01). Khóa đầy đủ: id@version.">
          <input value={version} disabled={running} onChange={(e) => setVersion(e.target.value)} style={wide} />
        </Field>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 12 }}>
        <Field label="VLA_ROBOT_ID đích" required hint="Phải khớp biến VLA_ROBOT_ID của Robot Agent.">
          <input value={robotId} disabled={running} onChange={(e) => setRobotId(e.target.value)} style={wide} />
        </Field>
        <Field label="VLA_SIM_NAMESPACE" required hint="Kết thúc bằng _sim (mặc định: yellowarm_sim).">
          <input value={simNs} disabled={running} onChange={(e) => setSimNs(e.target.value)} style={wide} />
        </Field>
        <Field label="exec_steps" required hint={`Số bước thực thi mỗi chunk (1..${model?.chunk_size || 40}).`}>
          <input type="number" min={1} max={model?.chunk_size || 100} value={execSteps} disabled={running}
            onChange={(e) => setExecSteps(e.target.value)} style={wide} />
        </Field>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 12 }}>
        <Field label="Tên camera ROS" required hint="Khớp topic /<ns>/<camera>/image_raw (vd: camera1).">
          <input value={cameras} disabled={running} onChange={(e) => setCameras(e.target.value)} style={wide} />
        </Field>
        <Field label="Dataset đối chiếu ONNX" hint="Dùng lấy frame thật kiểm định sai số PyTorch vs ONNX.">
          <select value={datasetId} disabled={running} onChange={(e) => setDatasetId(e.target.value)} style={wide}>
            {(dsList.data || []).map((d) => <option key={d.id} value={d.id}>{d.id}</option>)}
          </select>
        </Field>
        <Field label="GPU xuất ONNX" hint="Dùng cho bước đối chiếu mẫu chuẩn trên GPU.">
          <select value={gpuId} disabled={running} onChange={(e) => setGpuId(e.target.value)} style={wide}>
            <option value="auto">Tự động (GPU trống nhất)</option>
            {gpus.map((g) => (
              <option key={g.index} value={String(g.index)}>GPU #{g.index} (trống {g.free_gib}G)</option>
            ))}
          </select>
        </Field>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 10, flexWrap: 'wrap', gap: 8 }}>
        <label className="small" style={{ display: 'flex', alignItems: 'center', gap: 6, cursor: running ? 'default' : 'pointer' }}>
          <input type="checkbox" checked={overwrite} disabled={running} onChange={(e) => setOverwrite(e.target.checked)} style={{ width: 'auto' }} />
          Ghi đè nếu <code>{targetFile}</code> đã tồn tại
        </label>
        <a className="small muted" href={`/api/model-download?id=${encodeURIComponent(model.id)}`} download>
          Chỉ cần tải checkpoint PyTorch thô (.safetensors) để lưu trữ/nghiên cứu? Bấm tại đây
        </a>
      </div>

      {jobId && (
        <div className="panel" style={{ marginBottom: 12, padding: '10px 12px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
            <b>Job #{jobId}</b>
            <Badge kind={job?.status === 'succeeded' ? 'ok' : job?.status === 'failed' ? 'bad' : 'info'}>
              {job?.status === 'succeeded' ? 'Hoàn tất' : job?.status === 'failed' ? 'Lỗi' : 'Đang xuất ONNX & kiểm chứng (khoảng 1–3 phút)…'}
            </Badge>
          </div>
          {job?.status === 'failed' && job?.result?.error_hint && (
            <div className="note bad" style={{ marginBottom: 6 }}>{job.result.error_hint}</div>
          )}
          <pre style={{ background: 'var(--bg)', border: '1px solid var(--line)', borderRadius: 6, padding: 8, maxHeight: 200, overflow: 'auto', fontSize: 11.5, margin: 0, whiteSpace: 'pre-wrap' }}>
            {logs.length ? logs.join('\n') : 'Đang khởi chạy tiến trình xuất ONNX…'}
          </pre>
        </div>
      )}

      {err && <div className="note bad">{err}</div>}

      <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end' }}>
        <button className="btn" type="button" disabled={running} onClick={onClose}>Đóng</button>
        {doneBundle && (
          <a className="btn primary" href={`/api/bundles/${encodeURIComponent(doneBundle)}/download`} download>
            ⬇ Download Bundle (.zip)
          </a>
        )}
        <button className={'btn' + (doneBundle ? '' : ' primary')} type="button"
          disabled={busy || running || !bundleId.trim() || !version.trim()}
          onClick={startExport}>
          {running ? '⏳ Đang Export Bundle…' : doneBundle ? 'Export lại' : '📦 Export Bundle'}
        </button>
      </div>
    </Modal>
  )
}
