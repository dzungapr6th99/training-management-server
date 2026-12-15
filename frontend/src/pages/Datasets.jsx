import React from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { bytes, num, useApi } from '../api.js'
import { Field, Modal, wide } from '../forms.jsx'
import { Badge, KV, Load, ModelBadge, Page, Status, Table } from '../ui.jsx'
import EpisodeViewer from './EpisodeViewer.jsx'

function slugDatasetId(filename) {
  return (filename || '')
    .replace(/\.zip$/i, '')
    .replace(/[^A-Za-z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 80)
}

function UploadDatasetModal({ onClose, onUploaded }) {
  const [file, setFile] = React.useState(null)
  const [datasetId, setDatasetId] = React.useState('')
  const [overwrite, setOverwrite] = React.useState(false)
  const [dragOver, setDragOver] = React.useState(false)
  const [phase, setPhase] = React.useState('idle') // 'idle' | 'uploading' | 'extracting'
  const [progress, setProgress] = React.useState({ pct: 0, loaded: 0, total: 0, speedBps: 0 })
  const [err, setErr] = React.useState(null)
  const xhrRef = React.useRef(null)

  const pickFile = (f) => {
    if (!f) return
    setErr(null)
    setFile(f)
    if (!datasetId.trim()) {
      setDatasetId(slugDatasetId(f.name))
    }
  }

  const cancelUpload = () => {
    if (xhrRef.current) {
      xhrRef.current.abort()
      xhrRef.current = null
    }
    setPhase('idle')
  }

  const startUpload = () => {
    const did = datasetId.trim()
    if (!file || !did) return
    setErr(null)
    setPhase('uploading')
    setProgress({ pct: 0, loaded: 0, total: file.size, speedBps: 0 })

    const t0 = performance.now()
    const xhr = new XMLHttpRequest()
    xhrRef.current = xhr
    xhr.open('PUT', `/api/datasets/${encodeURIComponent(did)}/upload?overwrite=${overwrite ? 'true' : 'false'}`)

    xhr.upload.onprogress = (ev) => {
      if (!ev.lengthComputable) return
      const elapsedSec = Math.max(0.1, (performance.now() - t0) / 1000)
      const pct = Math.min(100, Math.round((ev.loaded / ev.total) * 100))
      setProgress({
        pct,
        loaded: ev.loaded,
        total: ev.total,
        speedBps: ev.loaded / elapsedSec,
      })
      if (ev.loaded >= ev.total) {
        setPhase('extracting')
      }
    }

    xhr.onload = () => {
      xhrRef.current = null
      let body = null
      try { body = JSON.parse(xhr.responseText) } catch { /* ignore */ }
      if (xhr.status >= 200 && xhr.status < 300) {
        setPhase('idle')
        onUploaded(body?.id || did)
      } else {
        setPhase('idle')
        setErr(body?.detail?.message || body?.detail || `Lỗi HTTP ${xhr.status}`)
      }
    }

    xhr.onerror = () => {
      xhrRef.current = null
      setPhase('idle')
      setErr('Mất kết nối mạng trong khi tải file lên server.')
    }

    xhr.onabort = () => {
      xhrRef.current = null
      setPhase('idle')
    }

    xhr.send(file)
  }

  const busy = phase !== 'idle'

  return (
    <Modal title="Upload Dataset LeRobot (.zip)" onClose={() => !busy && onClose()} wide>
      <p className="muted small" style={{ marginTop: 0 }}>
        Tải trực tiếp bộ dữ liệu chuẩn LeRobot (<code>.zip</code> chứa <code>meta/info.json</code>, <code>data/</code>, <code>videos/</code> — nén trực tiếp hoặc bọc trong 1 thư mục đều được). Dữ liệu được stream thẳng ra ổ cứng của server, giải nén và tự động lập chỉ mục.
      </p>

      <div
        onDragOver={(e) => { e.preventDefault(); if (!busy) setDragOver(true) }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragOver(false)
          if (!busy && e.dataTransfer.files?.[0]) pickFile(e.dataTransfer.files[0])
        }}
        style={{
          border: `2px dashed ${dragOver ? 'var(--ok)' : 'var(--line)'}`,
          borderRadius: 10,
          padding: '18px 16px',
          textAlign: 'center',
          marginBottom: 12,
          background: dragOver ? 'color-mix(in srgb, var(--ok) 8%, transparent)' : 'var(--bg)',
        }}>
        <input
          id="dataset-zip-input"
          type="file"
          accept=".zip,application/zip"
          disabled={busy}
          hidden
          onChange={(e) => pickFile(e.target.files?.[0])}
        />
        <label htmlFor="dataset-zip-input" className="btn" style={{ cursor: busy ? 'not-allowed' : 'pointer' }}>
          Chọn file .zip từ máy
        </label>
        <div className="small muted" style={{ marginTop: 8 }}>
          {file
            ? <>Đã chọn: <b>{file.name}</b> ({bytes(file.size)})</>
            : 'hoặc kéo-thả file dataset .zip (hỗ trợ nhiều GB) vào khung này'}
        </div>
      </div>

      <Field label="Tên Dataset (ID lưu trong datasets/lerobot/)" required
        hint="2–80 ký tự: chữ, số, dấu gạch dưới (_) hoặc gạch ngang (-).">
        <input
          value={datasetId}
          disabled={busy}
          placeholder="vd: dual_orca_shop_v2_head"
          onChange={(e) => setDatasetId(e.target.value)}
          style={wide}
        />
      </Field>

      <label className="small" style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 12, cursor: busy ? 'default' : 'pointer' }}>
        <input type="checkbox" checked={overwrite} disabled={busy} onChange={(e) => setOverwrite(e.target.checked)} style={{ width: 'auto' }} />
        Ghi đè nếu dataset trùng tên đã tồn tại trên server
      </label>

      {busy && (
        <div className="panel" style={{ marginBottom: 12, padding: '10px 12px' }}>
          <div className="small" style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
            <b>
              {phase === 'extracting'
                ? '⏳ Đã truyền 100% — Server đang kiểm tra, giải nén & quét chỉ mục…'
                : `Đang tải lên server… ${progress.pct}%`}
            </b>
            <span className="muted">
              {bytes(progress.loaded)} / {bytes(progress.total)}
              {phase === 'uploading' && progress.speedBps > 0 ? ` · ${bytes(progress.speedBps)}/s` : ''}
            </span>
          </div>
          <div className="bar" style={{ height: 8 }}>
            <i style={{ width: `${phase === 'extracting' ? 100 : progress.pct}%`, transition: 'width .2s ease' }} />
          </div>
        </div>
      )}

      {err && <div className="note bad">{err}</div>}

      <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end' }}>
        {busy ? (
          <button className="btn" type="button" disabled={phase === 'extracting'} onClick={cancelUpload}>
            Huỷ tải lên
          </button>
        ) : (
          <button className="btn" type="button" onClick={onClose}>Đóng</button>
        )}
        <button className="btn primary" type="button" disabled={busy || !file || !datasetId.trim()} onClick={startUpload}>
          {phase === 'uploading' ? `Đang tải (${progress.pct}%)…` : phase === 'extracting' ? 'Đang giải nén…' : 'Bắt đầu Upload'}
        </button>
      </div>
    </Modal>
  )
}

function Episodes({ dataset }) {
  const [q, setQ] = React.useState('')
  const [page, setPage] = React.useState(0)
  const [sel, setSel] = React.useState(null)
  const selectedButton = React.useRef(null)
  React.useLayoutEffect(() => {
    selectedButton.current?.closest('tr')?.scrollIntoView({ block: 'start' })
  }, [sel])
  const size = 15
  const st = useApi(`/datasets/${dataset}/episodes?offset=${page * size}&limit=${size}${q ? `&q=${encodeURIComponent(q)}` : ''}`)
  const toggle = (episode) => setSel((current) => current === episode ? null : episode)
  const changePage = (next) => { setSel(null); setPage(next) }
  return (
    <>
      <h2>Episodes {st.data && <span className="muted small">({num(st.data.total)})</span>}</h2>
      <div className="filters">
        <input placeholder="Lọc theo câu lệnh hoặc số episode (vd: blue cylinder, 301)" value={q} onChange={(e) => { setQ(e.target.value); changePage(0) }} style={{ minWidth: 340 }} />
        <button className="btn sm" disabled={page === 0} onClick={() => changePage(page - 1)}>‹</button>
        <span className="small muted">trang {page + 1}{st.data ? ` / ${Math.max(1, Math.ceil(st.data.total / size))}` : ''}</span>
        <button className="btn sm" disabled={!st.data || (page + 1) * size >= st.data.total} onClick={() => changePage(page + 1)}>›</button>
      </div>
      <Load state={st}>{(d) => (
        <Table empty="Không có episode khớp" rows={d.episodes.map((e) => ({ ...e, id: e.episode }))}
          onRow={(r) => toggle(r.episode)}
          renderDetail={(r) => sel === r.episode && <EpisodeViewer dataset={dataset} episode={r.episode} />}
          cols={[
          { h: 'Ep', n: true, r: (e) => (
            <button className="btn sm" ref={sel === e.episode ? selectedButton : null}
              aria-label={`Episode ${e.episode}`} aria-expanded={sel === e.episode}
              onClick={(event) => { event.stopPropagation(); toggle(e.episode) }}>
              {e.episode} <span aria-hidden="true">{sel === e.episode ? '▾' : '▸'}</span>
            </button>
          ) },
          { h: 'Câu lệnh', r: (e) => e.task },
          { h: 'Frame', n: true, r: (e) => e.length },
          { h: 'Giây', n: true, r: (e) => e.seconds },
        ]} />
      )}</Load>
    </>
  )
}

export function Datasets() {
  const [robot, setRobot] = React.useState('')
  const [showOld, setShowOld] = React.useState(true)
  const [uploadOpen, setUploadOpen] = React.useState(false)
  const robots = useApi('/robots')
  const st = useApi(`/datasets?include_old=${showOld}${robot ? `&robot=${robot}` : ''}`)
  const nav = useNavigate()
  return (
    <Page
      title="Datasets"
      sub="Bộ dữ liệu LeRobot trong datasets/lerobot (số episode/frame đọc từ meta/info.json)."
      actions={
        <div style={{ display: 'flex', gap: 8 }}>
          <button className="btn" onClick={() => st.reload()}>Làm mới</button>
          {import.meta.env.VITE_INTEGRATED_STUDIO === "1" ? (
            <a className="btn primary" href="/datasets/upload">+ Upload Dataset (.zip)</a>
          ) : (
            <button className="btn primary" onClick={() => setUploadOpen(true)}>+ Upload Dataset (.zip)</button>
          )}
        </div>
      }>
      <div className="filters">
        <select value={robot} onChange={(e) => setRobot(e.target.value)}>
          <option value="">Mọi robot</option>
          {(robots.data || []).map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
        </select>
        <label className="small"><input type="checkbox" checked={showOld} onChange={(e) => setShowOld(e.target.checked)} /> hiện cả bản cũ/đã bỏ</label>
      </div>
      <Load state={st}>{(rows) => (
        <Table rows={rows} onRow={(r) => nav(`/datasets/${r.id}`)} cols={[
          { h: 'Dataset', r: (d) => <code>{d.id}</code> },
          { h: 'Robot', r: (d) => d.robot_id || <span className="muted">?</span> },
          { h: 'Task', r: (d) => d.task_id || '—' },
          { h: 'Trạng thái', r: (d) => <Status s={d.status} /> },
          { h: 'Episode', n: true, r: (d) => num(d.episodes) },
          { h: 'Frame', n: true, r: (d) => num(d.frames) },
          { h: 'State/Action', n: true, r: (d) => `${d.state_dim}/${d.action_dim}` },
          { h: 'Camera', r: (d) => (d.cameras || []).join(', ') },
          { h: 'Dung lượng', n: true, r: (d) => bytes(d.size_bytes) },
        ]} />
      )}</Load>
      {uploadOpen && (
        <UploadDatasetModal
          onClose={() => setUploadOpen(false)}
          onUploaded={(newId) => {
            setUploadOpen(false)
            st.reload()
            nav(`/datasets/${encodeURIComponent(newId)}`)
          }}
        />
      )}
    </Page>
  )
}

function Dist({ title, data }) {
  const entries = Object.entries(data).filter(([, v]) => typeof v === 'number')
  if (!entries.length) return null
  const max = Math.max(...entries.map(([, v]) => v))
  return (
    <div className="panel" style={{ minWidth: 0 }}>
      <b className="small">{title}</b>
      {entries.map(([k, v]) => (
        <div key={k} style={{ margin: '6px 0' }}>
          <div className="small" style={{ display: 'flex', justifyContent: 'space-between' }}><span>{k}</span><span className="muted">{v}</span></div>
          <div className="bar"><i style={{ width: `${(v / max) * 100}%` }} /></div>
        </div>
      ))}
    </div>
  )
}

export function DatasetDetail() {
  const { id } = useParams()
  const st = useApi(`/datasets/${id}`)
  return (
    <Load state={st}>{(d) => {
      const s = d.stats || {}
      const scalars = Object.entries(s).filter(([, v]) => typeof v !== 'object')
      const dists = Object.entries(s).filter(([, v]) => v && typeof v === 'object' && !Array.isArray(v))
      return (
        <Page crumb={<Link to="/datasets">Datasets</Link>} title={d.id} sub={d.note}>
          <div className="panel">
            <KV items={[
              ['Trạng thái', <Status s={d.status} />],
              ['Robot', d.robot_id ? <Link to={`/robots/${d.robot_id}`}>{d.robot_id}</Link> : null],
              ['Task', d.task_id], ['robot_type', <code>{d.robot_type}</code>],
              ['Episode / Frame', `${num(d.episodes)} / ${num(d.frames)} (${d.fps} fps)`],
              ['Số câu lệnh khác nhau', d.n_tasks],
              ['State / Action', `${d.state_dim}-D / ${d.action_dim}-D`],
              ['Camera', (d.cameras || []).join(', ')],
              ['Dung lượng', `${bytes(d.size_bytes)} (${d.video_files} file video)`],
              ['Đường dẫn', <code>{d.path}</code>],
              ['Tên chiều state', d.feature_names?.state && <span className="small mono">{d.feature_names.state.join(', ')}</span>],
            ]} />
          </div>
          <Episodes dataset={d.id} />
          {d.trained_runs.length > 0 && (
            <>
              <h2>Đã dùng để train</h2>
              <Table rows={d.trained_runs} cols={[
                { h: 'Run', r: (r) => <Link to={`/runs/${r.id}`}><code>{r.id}</code></Link> },
                { h: 'Loại', r: (r) => <ModelBadge t={r.model_type} /> },
                { h: 'Step', n: true, r: (r) => num(r.steps) }]} />
            </>
          )}
          {d.stats && (
            <>
              <h2>Thống kê độ phủ <span className="muted small">(results/dataset_stats.json)</span></h2>
              {scalars.length > 0 && <div className="panel"><KV items={scalars.map(([k, v]) => [k, String(v)])} /></div>}
              <div className="cards" style={{ marginTop: 12, gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))' }}>
                {dists.map(([k, v]) => <Dist key={k} title={k} data={v} />)}
              </div>
              <p className="muted small">Các nhóm có giá trị lồng nhau (ví dụ độ dài episode) xem trực tiếp trong file JSON.</p>
            </>
          )}
          {!d.stats && <p className="muted small" style={{ marginTop: 16 }}>Dataset này chưa có thống kê độ phủ trong results/dataset_stats.json.</p>}
        </Page>
      )
    }}</Load>
  )
}
