import React from 'react'
import { Link } from 'react-router-dom'
import { api, bytes, num, useApi } from '../api.js'
import ExportBundleModal from '../ExportBundleModal.jsx'
import { Field, Modal, wide } from '../forms.jsx'
import TrainingCharts, { LiveGpuChart } from '../TrainingCharts.jsx'
import { Badge, KV, Load, Page, Table } from '../ui.jsx'

const STAT = {
  queued: ['', 'chờ'], running: ['info', 'đang chạy'], succeeded: ['ok', 'xong'], failed: ['bad', 'lỗi'],
  cancelled: ['warn', 'đã huỷ'], interrupted: ['warn', 'bị ngắt'],
}
const JobStatus = ({ s }) => <Badge kind={(STAT[s] || [''])[0]}>{(STAT[s] || ['', s])[1]}</Badge>

function stamp() {
  const d = new Date(); const p = (n) => String(n).padStart(2, '0')
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}`
}

function estimateVram(cfg, mode, modules) {
  if (!cfg) return 0
  const preset = mode && (!modules || (cfg.architecture || []).every((m) => Boolean(modules[m.key]) === Boolean(mode.modules?.[m.key])))
  if (preset && mode.vram_est_gib != null) return Number(mode.vram_est_gib)
  const active = modules || (mode && mode.modules) || {}
  let total = Number(cfg.base_vram_gib || 4)
  for (const m of (cfg.architecture || [])) {
    if (active[m.key]) total += Number(m.vram_gib || 0)
  }
  return Math.round(total * 10) / 10
}

// Recommended values of one mode: the Train set, or the Test (smoke) set = Train + mode.smoke
function presetParams(mode, smoke) {
  const d = { ...(mode?.defaults || {}) }
  if (!smoke) return d
  if (mode?.smoke) return { ...d, ...mode.smoke }
  if (d.smoke_steps) {
    d.steps = d.smoke_steps
    if (d.save_steps) d.save_steps = d.smoke_steps
  }
  return d
}

// Biggest preset that fits this GPU, else the config's own recommended mode
function defaultMode(cfg, gpu) {
  const fit = (cfg.modes || []).filter((m) => m.min_gpu_gib && gpu && gpu.total_gib >= m.min_gpu_gib)
    .sort((a, b) => b.min_gpu_gib - a.min_gpu_gib)
  if (fit.length) return fit[0]
  const tooBig = (m) => m.min_gpu_gib && gpu && gpu.total_gib < m.min_gpu_gib
  return cfg.modes.find((m) => m.recommended && !tooBig(m)) || cfg.modes.find((m) => !tooBig(m)) || cfg.modes[0]
}

const PRESET_COLS = ['steps', 'batch_size', 'grad_accum', 'lr', 'holdout_every', 'policy_check', 'save_steps', 'save_total_limit',
  'save_only_model', 'shard_size', 'num_workers', 'state_dropout_prob']

function PresetTable({ cfg, gpu, totalFrames, modeId, smoke, onPick }) {
  const [open, setOpen] = React.useState(true)
  const defs = Object.fromEntries((cfg.params || []).map((p) => [p.key, p]))
  const keys = PRESET_COLS.filter((k) => defs[k] && (cfg.modes || []).some((m) => m.defaults?.[k] !== undefined))
  const show = (v) => (v === undefined || v === null ? '—' : v === true ? 'bật' : v === false ? 'tắt' : typeof v === 'number' && v >= 1000 ? num(v) : String(v))
  const cell = { padding: '5px 8px', whiteSpace: 'nowrap', textAlign: 'right' }
  const left = { ...cell, textAlign: 'left' }
  return (
    <div style={{ margin: '10px 0' }}>
      <button type="button" className="btn sm" onClick={() => setOpen((x) => !x)}>
        {open ? '▾' : '▸'} Bảng tham số khuyến nghị (Test / Train cho từng bản)
      </button>
      {open && (
        <div style={{ overflowX: 'auto', marginTop: 8, border: '1px solid var(--line)', borderRadius: 8 }}>
          <table style={{ fontSize: 12, width: '100%' }}>
            <thead>
              <tr>
                <th style={left}>Bản</th><th style={left}>Bộ</th><th style={cell}></th>
                <th style={cell}>Batch thực</th>
                {totalFrames > 0 && <th style={cell} title="Ước lượng: steps × batch thực ÷ số frame được train">Lượt dữ liệu</th>}
                <th style={cell}>VRAM</th>
                {keys.map((k) => <th key={k} style={{ ...cell, whiteSpace: 'normal' }} title={defs[k].hint}>{defs[k].label}</th>)}
              </tr>
            </thead>
            <tbody>
              {(cfg.modes || []).flatMap((m) => [true, false].map((sm) => {
                const v = presetParams(m, sm)
                const active = m.id === modeId && sm === smoke
                const eff = (Number(v.batch_size) || 1) * (Number(v.grad_accum) || 1)
                const kept = totalFrames * (v.holdout_every > 1 ? 1 - 1 / v.holdout_every : 1)
                const over = gpu && m.vram_est_gib > gpu.total_gib
                return (
                  <tr key={m.id + sm} style={{ background: active ? 'var(--accent-soft)' : undefined, borderTop: sm ? '2px solid var(--line)' : undefined }}>
                    {sm && <td rowSpan={2} style={{ ...left, fontWeight: 600, background: 'var(--bg)' }} title={m.description}>{m.name}</td>}
                    <td style={left}><Badge kind={sm ? 'info' : 'ok'}>{sm ? 'Test' : 'Train'}</Badge></td>
                    <td style={cell}>
                      <button type="button" className={'btn sm' + (active ? ' primary' : '')} onClick={() => onPick(m, sm)}>
                        {active ? 'Đang dùng' : 'Dùng bộ này'}
                      </button>
                    </td>
                    <td style={cell}>{eff}</td>
                    {totalFrames > 0 && <td style={cell}>{((v.steps || 0) * eff / kept).toFixed(sm ? 2 : 1)}</td>}
                    <td style={{ ...cell, color: over ? 'var(--bad)' : undefined }}>{m.vram_est_gib != null ? `~${m.vram_est_gib} GiB${over ? ' (thiếu)' : ''}` : '—'}</td>
                    {keys.map((k) => <td key={k} style={cell}>{show(v[k])}</td>)}
                  </tr>
                )
              }))}
            </tbody>
          </table>
          <div className="muted small" style={{ padding: '6px 10px' }}>
            Test: chạy ít step để chắc train, lưu checkpoint và kiểm tra policy đều chạy được; model thu được không dùng được. Train: bộ chạy thật.
          </div>
        </div>
      )}
    </div>
  )
}

function downloadJson(filename, obj) {
  const clean = Object.fromEntries(Object.entries(obj).filter(([k]) => !k.startsWith('_')))
  const blob = new Blob([JSON.stringify(clean, null, 2) + '\n'], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url; a.download = filename; a.click()
  URL.revokeObjectURL(url)
}

function UploadConfigModal({ templateCfg, onClose, onUploaded }) {
  const [text, setText] = React.useState('')
  const [err, setErr] = React.useState(null)
  const [busy, setBusy] = React.useState(false)

  const onFile = async (e) => {
    const file = e.target.files?.[0]
    if (!file) return
    setErr(null)
    try { setText(await file.text()) } catch (ex) { setErr(String(ex)) }
  }

  const loadTemplate = () => {
    if (!templateCfg) return
    const clean = Object.fromEntries(Object.entries(templateCfg).filter(([k]) => !k.startsWith('_')))
    setText(JSON.stringify(clean, null, 2))
    setErr(null)
  }

  const save = async () => {
    setErr(null)
    let parsed
    try { parsed = JSON.parse(text) } catch (e) { setErr(`JSON không hợp lệ: ${e.message}`); return }
    setBusy(true)
    try {
      const saved = await api('/train-configs', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(parsed),
      })
      onUploaded(saved.id)
    } catch (e) { setErr(e.message) } finally { setBusy(false) }
  }

  return (
    <Modal title="Upload / Cập nhật Config Training Model (JSON)" onClose={onClose} wide>
      <p className="muted small" style={{ marginTop: 0 }}>
        Tải lên file <code>.json</code> cấu hình tham số training cho model (do bạn hoặc AI sinh ra). Nếu trùng <code>id</code> của model có sẵn, bản tải lên sẽ ghi đè cấu hình mặc định; nếu <code>id</code> mới, model mới sẽ xuất hiện ngay trong tab Jobs.
      </p>
      <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 10, flexWrap: 'wrap' }}>
        <input type="file" accept=".json,application/json" onChange={onFile} />
        {templateCfg && <button className="btn sm" type="button" onClick={loadTemplate}>Nạp mẫu từ "{templateCfg.id}"</button>}
      </div>
      <Field label="Nội dung JSON config" required hint="Các trường bắt buộc: id, name, runner ('groot_native' | 'lerobot' | 'external_cmd'), modes[], params[].">
        <textarea value={text} onChange={(e) => setText(e.target.value)} rows={16} spellCheck={false}
          placeholder='{\n  "schema_version": 1,\n  "id": "my_vla_model",\n  "name": "My VLA Model",\n  "runner": "lerobot",\n  ...\n}'
          style={{ ...wide, fontFamily: 'var(--mono)', fontSize: 12 }} />
      </Field>
      {err && <div className="note bad">{err}</div>}
      <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end' }}>
        <button className="btn" onClick={onClose}>Hủy</button>
        <button className="btn primary" disabled={busy || !text.trim()} onClick={save}>{busy ? 'Đang lưu…' : 'Upload config'}</button>
      </div>
    </Modal>
  )
}

function ParamInput({ p, value, recommended, onChange }) {
  const isDiff = recommended !== undefined && String(value) !== String(recommended)
  if (p.type === 'bool') {
    return (
      <div className="param-card">
        <label style={{ cursor: 'pointer' }}>
          <span>{p.label}</span>
          <input type="checkbox" checked={Boolean(value)} onChange={(e) => onChange(e.target.checked)} style={{ width: 'auto' }} />
        </label>
        {p.hint && <div className="param-hint">{p.hint}</div>}
      </div>
    )
  }
  return (
    <div className="param-card">
      <label>
        <span>{p.label}</span>
        {recommended !== undefined && (
          <span className="muted" style={{ fontSize: 11, fontWeight: 500 }}>
            gợi ý: <code style={{ fontSize: 11, color: isDiff ? 'var(--warn)' : undefined }}>{String(recommended)}</code>
          </span>
        )}
      </label>
      {p.type === 'select' ? (
        <select value={value ?? ''} onChange={(e) => onChange(e.target.value)}>
          {(p.options || []).map((o) => <option key={o} value={o}>{o}</option>)}
        </select>
      ) : p.type === 'int' || p.type === 'float' ? (
        <input type="number" value={value ?? ''} min={p.min} max={p.max}
          step={p.step ?? (p.type === 'int' ? 1 : 'any')}
          onChange={(e) => onChange(e.target.value === '' ? '' : Number(e.target.value))} />
      ) : (
        <input type="text" value={value ?? ''} onChange={(e) => onChange(e.target.value)} />
      )}
      {p.hint && <div className="param-hint">{p.hint}</div>}
    </div>
  )
}

function NewTrain({ onStarted, refreshToken }) {
  const tc = useApi('/train-configs')
  const ds = useApi('/datasets?include_old=false')
  React.useEffect(() => { if (refreshToken) tc.reload() }, [refreshToken])
  const configs = tc.data?.configs || []
  const gpus = tc.data?.gpus || []
  const canTrainLeRobot = !tc.data || tc.data.can_train_lerobot
  const grootDatasets = tc.data?.groot_datasets || []
  const rows = ds.data || []

  const [modelId, setModelId] = React.useState('groot')
  const [modeId, setModeId] = React.useState('')
  const [modules, setModules] = React.useState({})
  const [params, setParams] = React.useState({})
  const [smoke, setSmoke] = React.useState(false)
  const [datasetId, setDatasetId] = React.useState('')
  const [gpuChoice, setGpuChoice] = React.useState('auto')
  const [runName, setRunName] = React.useState('')
  const [showAdv, setShowAdv] = React.useState(false)
  const [uploadOpen, setUploadOpen] = React.useState(false)
  const [preview, setPreview] = React.useState(null)
  const [err, setErr] = React.useState(null)
  const [busy, setBusy] = React.useState(false)

  const gpu = React.useMemo(() => {
    if (!gpus.length) return tc.data?.gpu || null
    if (!gpuChoice || gpuChoice === 'auto') {
      return [...gpus].sort((a, b) => b.free_gib - a.free_gib)[0]
    }
    const firstIdx = Number(String(gpuChoice).split(',')[0])
    return gpus.find((g) => g.index === firstIdx) || gpus[0]
  }, [gpus, gpuChoice, tc.data?.gpu])

  const cfg = configs.find((c) => c.id === modelId) || configs[0]
  const mode = cfg?.modes?.find((m) => m.id === modeId) || cfg?.modes?.find((m) => m.recommended) || cfg?.modes?.[0]

  const applyMode = React.useCallback((c, m, isSmoke) => {
    if (!c || !m) return
    setModeId(m.id)
    setModules({ ...(m.modules || {}) })
    setSmoke(Boolean(isSmoke))
    setParams(presetParams(m, isSmoke))
    setPreview(null)
  }, [])

  // Initialize default model/mode when configs arrive
  React.useEffect(() => {
    if (!cfg) return
    if (cfg.id !== modelId) setModelId(cfg.id)
    applyMode(cfg, defaultMode(cfg, gpu), false)
  }, [cfg?.id, configs.length])

  // Pick a compatible default dataset when model or dataset list changes
  React.useEffect(() => {
    if (!rows.length || !cfg) return
    const pref = cfg.dataset_rules?.default_dataset
    if (pref && rows.some((d) => d.id === pref)) { setDatasetId(pref); return }
    if (cfg.runner === 'groot_native' && grootDatasets.length) {
      const match = rows.find((d) => grootDatasets.includes(d.id))
      if (match) { setDatasetId(match.id); return }
    }
    if (!datasetId || !rows.some((d) => d.id === datasetId)) {
      setDatasetId(rows.find((d) => d.id === 'yellowarm_pallet_L1')?.id || rows[0].id)
    }
  }, [cfg?.id, rows.length, grootDatasets.length])

  const onSelectModel = (id) => {
    setModelId(id)
    setErr(null); setPreview(null)
    const nextCfg = configs.find((c) => c.id === id)
    if (nextCfg) {
      applyMode(nextCfg, defaultMode(nextCfg, gpu), false)
    }
  }

  const onSelectMode = (mid) => {
    const m = cfg?.modes?.find((x) => x.id === mid)
    if (m) applyMode(cfg, m, smoke)
  }

  const onToggleSmoke = (nextSmoke) => {
    if (!mode) return
    const from = presetParams(mode, smoke)
    const to = presetParams(mode, nextSmoke)
    setSmoke(nextSmoke)
    // only the values the two sets disagree on change; the user's other edits stay
    setParams((prev) => ({ ...prev, ...Object.fromEntries(Object.entries(to).filter(([k, v]) => from[k] !== v)) }))
    setPreview(null)
  }

  const onToggleModule = (key) => {
    const next = { ...modules, [key]: !modules[key] }
    setModules(next)
    const customMode = cfg?.modes?.find((m) => m.id === 'custom')
    if (customMode && modeId !== 'custom') setModeId('custom')
    setPreview(null)
  }

  const setParam = (key, val) => {
    setParams((prev) => ({ ...prev, [key]: val }))
    setPreview(null)
  }

  const rec = presetParams(mode, smoke)
  const vramEst = estimateVram(cfg, mode, modules)
  const vramOver = gpu && vramEst > gpu.total_gib
  const effBatch = (Number(params.batch_size) || 1) * (Number(params.grad_accum) || 1)
  const autoName = `studio_${cfg?.id || modelId}_${(modeId || 'train').replace(/_16gb$/, '')}${smoke ? '_smoke' : ''}_${datasetId.replace('yellowarm_', '')}`.slice(0, 46) + `_${stamp()}`
  const effectiveRunName = runName.trim() || autoName

  const buildPayload = () => ({
    dataset_id: datasetId,
    model_type: cfg?.id || modelId,
    mode_id: mode?.id || null,
    modules,
    steps: Number(params.steps) || 100,
    batch_size: Number(params.batch_size) || 1,
    params,
    gpu_id: gpuChoice,
    run_name: effectiveRunName,
  })

  const runPreview = async () => {
    setErr(null)
    try {
      const r = await api('/jobs/train/preview', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(buildPayload()),
      })
      setPreview(r)
    } catch (e) { setErr(e.message) }
  }

  const go = async () => {
    setErr(null); setBusy(true)
    try {
      const r = await api('/jobs/train', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(buildPayload()),
      })
      onStarted(r.id)
    } catch (e) { setErr(e.message) } finally { setBusy(false) }
  }

  const removeUploaded = async () => {
    if (!cfg) return
    setErr(null)
    try {
      await api(`/train-configs/${encodeURIComponent(cfg.id)}`, { method: 'DELETE' })
      tc.reload()
    } catch (e) { setErr(e.message) }
  }

  const prepareGroot = async () => {
    if (!datasetId) return
    setErr(null); setBusy(true)
    try {
      const r = await api('/jobs/prepare-groot', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ dataset_id: datasetId }),
      })
      onStarted(r.id)
    } catch (e) { setErr(e.message) } finally { setBusy(false) }
  }

  const basicParams = (cfg?.params || []).filter((p) => p.tier !== 'advanced')
  const advParams = (cfg?.params || []).filter((p) => p.tier === 'advanced')
  const canRun = cfg && (cfg.runner !== 'lerobot' || canTrainLeRobot)
  const selectedDs = rows.find((d) => d.id === datasetId)

  return (
    <div className="panel">
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', marginBottom: 10 }}>
        <b style={{ fontSize: 15 }}>Chạy train mới</b>
        {gpu && (
          <Badge kind="info">
            {gpu.index != null ? `GPU #${gpu.index} · ` : ''}{gpu.name} · {gpu.total_gib} GiB (trống {gpu.free_gib} GiB)
          </Badge>
        )}
        <span style={{ flex: 1 }} />
        <button className="btn sm" type="button" onClick={() => setUploadOpen(true)}>+ Upload config JSON</button>
        {cfg && <button className="btn sm" type="button" onClick={() => downloadJson(`${cfg.id}.json`, cfg)}>Tải JSON</button>}
        {cfg?._source === 'uploaded' && (
          <button className="btn sm" type="button" style={{ color: 'var(--warn)' }} onClick={removeUploaded}>
            {cfg._has_builtin ? 'Khôi phục mặc định' : 'Xóa config'}
          </button>
        )}
      </div>

      {/* Row 1: Model + Dataset + Run name */}
      {tc.error && (
        <div className="note bad">
          Không tải được danh sách model (<code>/api/train-configs</code>): {String(tc.error.message || tc.error)}. Hãy khởi động lại backend Training Studio.
        </div>
      )}
      {!tc.data && !tc.error && <p className="muted small">Đang tải danh sách config model…</p>}
      <div className="filters" style={{ marginBottom: 8 }}>
        <select value={cfg?.id || ''} onChange={(e) => onSelectModel(e.target.value)} style={{ minWidth: 250, fontWeight: 600 }}>
          {configs.map((c) => (
            <option key={c.id} value={c.id}>
              {c.name}{c._source === 'uploaded' ? ' [uploaded]' : ''}
            </option>
          ))}
        </select>
        <select value={datasetId} onChange={(e) => { setDatasetId(e.target.value); setPreview(null) }} style={{ minWidth: 250 }}>
          {rows.map((d) => {
            const gOk = cfg?.runner === 'groot_native' && grootDatasets.includes(d.id)
            return (
              <option key={d.id} value={d.id}>
                {d.id} ({num(d.episodes)} ep · {d.state_dim}-D){gOk ? ' ★ GR00T ready' : ''}
              </option>
            )
          })}
        </select>
        {gpus.length > 0 && (
          <select value={gpuChoice} onChange={(e) => { setGpuChoice(e.target.value); setPreview(null) }} style={{ minWidth: 220 }} title="Chọn card GPU cho job train">
            <option value="auto">GPU: Tự động (trống nhiều nhất)</option>
            {gpus.map((g) => (
              <option key={g.index} value={String(g.index)}>
                GPU #{g.index} · {g.name} (trống {g.free_gib}/{g.total_gib} GiB)
              </option>
            ))}
            {gpus.length > 1 && (cfg?.runner === 'groot_native' || cfg?.base_model?.use_torchrun) && (
              <option value={gpus.map((g) => g.index).join(',')}>
                Tất cả {gpus.length} GPU ({gpus.map((g) => `#${g.index}`).join(',')})
              </option>
            )}
          </select>
        )}
        <input value={runName} placeholder={autoName} onChange={(e) => setRunName(e.target.value)} style={{ flex: 1, minWidth: 220 }} />
      </div>

      {cfg && (
        <>
          <div className="small muted" style={{ marginBottom: 8 }}>
            <Badge>{cfg.vendor || cfg.runner}</Badge>{' '}
            <Badge kind={cfg._source === 'uploaded' ? 'info' : ''}>{cfg._source === 'uploaded' ? 'custom config' : 'built-in'}</Badge>{' '}
            {cfg.description}
          </div>

          <PresetTable cfg={cfg} gpu={gpu} totalFrames={Number(selectedDs?.frames) || 0} modeId={mode?.id} smoke={smoke}
            onPick={(m, sm) => applyMode(cfg, m, sm)} />

          {/* Row 2: Training Modes + Smoke/Full toggle */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', marginTop: 10 }}>
            <span className="small" style={{ fontWeight: 600 }}>Chế độ train (Mode):</span>
            <div className="mode-pills" style={{ margin: 0, flex: 1 }}>
              {(cfg.modes || []).map((m) => (
                <button key={m.id} type="button" className={'mode-pill' + (mode?.id === m.id ? ' active' : '')}
                  onClick={() => onSelectMode(m.id)}>
                  {m.name}{m.recommended ? ' ★' : ''}
                </button>
              ))}
            </div>
            <div style={{ display: 'flex', gap: 4 }}>
              <button type="button" className={'btn sm' + (!smoke ? ' primary' : '')} onClick={() => onToggleSmoke(false)}>Train chuẩn</button>
              <button type="button" className={'btn sm' + (smoke ? ' primary' : '')} onClick={() => onToggleSmoke(true)}>Smoke test</button>
              <button type="button" className="btn sm" onClick={() => applyMode(cfg, mode, smoke)}>Áp dụng gợi ý</button>
            </div>
          </div>

          {mode?.description && <div className="small muted" style={{ marginTop: 6 }}>{mode.description}</div>}

          {/* Row 3: Architecture Module Pill Bar */}
          {(cfg.architecture || []).length > 0 && (
            <div className="mod-bar">
              <span className="small" style={{ fontWeight: 600 }}>Thành phần model:</span>
              {cfg.architecture.map((m) => {
                const on = Boolean(modules[m.key])
                const toggleable = Boolean(m.cli_true || m.cli_false)
                return (
                  <button key={m.key} type="button"
                    className={'mod-pill' + (on ? ' on' : '')}
                    disabled={!toggleable}
                    title={toggleable ? 'Bấm để bật/tắt train module này (chuyển sang Custom)' : 'Module luôn được train'}
                    onClick={() => toggleable && onToggleModule(m.key)}>
                    {on ? '🔓 Train' : '🔒 Freeze'} · {m.label}
                  </button>
                )
              })}
            </div>
          )}

          {/* Row 4: Recommendation & Hardware Guard Banner */}
          <div className={'note ' + (vramOver ? 'bad' : 'ok')} style={{ display: 'flex', flexWrap: 'wrap', gap: 14, alignItems: 'center', fontSize: 12.5 }}>
            <span>
              <b>VRAM dự kiến:</b> ~{vramEst} GiB
              {gpu ? (vramOver
                ? ` > ${gpu.total_gib} GiB (${gpu.name}) — có thể OOM hoặc rất chậm!`
                : ` / ${gpu.total_gib} GiB (${gpu.name}) — phù hợp`) : ''}
            </span>
            <span><b>Effective batch:</b> {effBatch}{params.grad_accum > 1 ? ` (${params.batch_size} × ${params.grad_accum})` : ''}</span>
            {selectedDs && <span><b>Dataset:</b> {num(selectedDs.episodes)} ep · {selectedDs.state_dim}-D</span>}
            {cfg.runner === 'groot_native' && datasetId && !grootDatasets.includes(datasetId) && (
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <span><b>Tự động bước [1/2]:</b> khi bấm <b>Chạy train</b>, hệ thống sẽ tự đóng gói <code>{datasetId}</code> sang chuẩn gốc NVIDIA GR00T (lần sau dùng lại ngay), hoặc:</span>
                <button type="button" className="btn sm" disabled={busy} onClick={prepareGroot}>
                  Chuẩn bị riêng trước
                </button>
              </span>
            )}
            {cfg.dataset_rules?.supported_state_dims && selectedDs && !cfg.dataset_rules.supported_state_dims.includes(selectedDs.state_dim) && (
              <span className="err"><b>Lưu ý:</b> base SmolVLA hiện có cho {cfg.dataset_rules.supported_state_dims.join(' / ')}-D (dataset đang chọn là {selectedDs.state_dim}-D).</span>
            )}
          </div>

          {/* Row 5: Basic Parameters */}
          <div className="param-grid">
            {basicParams.map((p) => (
              <ParamInput key={p.key} p={p} value={params[p.key]}
                recommended={rec[p.key]}
                onChange={(v) => setParam(p.key, v)} />
            ))}
          </div>

          {/* Row 6: Collapsible Advanced Parameters */}
          {advParams.length > 0 && (
            <div style={{ marginTop: 6 }}>
              <button type="button" className="btn sm" onClick={() => setShowAdv((x) => !x)}>
                {showAdv ? '▾ Ẩn tham số nâng cao' : `▸ Tham số nâng cao (${advParams.length})`}
              </button>
              {showAdv && (
                <div className="param-grid" style={{ marginTop: 8 }}>
                  {advParams.map((p) => (
                    <ParamInput key={p.key} p={p} value={params[p.key]} recommended={rec[p.key]} onChange={(v) => setParam(p.key, v)} />
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Row 7: Action buttons */}
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginTop: 12, flexWrap: 'wrap' }}>
            <button className="btn primary" disabled={busy || !datasetId || !canRun} onClick={go}>
              {busy ? 'Đang gửi…' : `Chạy train (${cfg.id} · ${mode?.id || ''})`}
            </button>
            <button className="btn" type="button" disabled={!datasetId} onClick={runPreview}>Xem lệnh CLI</button>
            <span className="muted small">
              Runner: <code>{cfg.runner}</code> · Ghi vào <code>outputs/{effectiveRunName}</code> (không ghi đè run cũ).
            </span>
          </div>
        </>
      )}

      {preview && (
        <div style={{ marginTop: 10 }}>
          {(preview.warnings || []).map((w, i) => <div key={i} className="note">{w}</div>)}
          <pre style={{ background: 'var(--bg)', border: '1px solid var(--line)', borderRadius: 8, padding: 10, fontSize: 12, overflowX: 'auto', whiteSpace: 'pre-wrap', margin: '6px 0 0' }}>
            {preview.cmd_str}
          </pre>
        </div>
      )}

      {cfg?.runner === 'lerobot' && !canTrainLeRobot && (
        <div className="note">Máy này chưa có môi trường train LeRobot (thiếu <code>STUDIO_TRAIN_PYTHON</code>), nên chỉ xem preview / chạy model có runner riêng.</div>
      )}
      {err && <div className="note bad">{err}</div>}
      {uploadOpen && (
        <UploadConfigModal templateCfg={cfg} onClose={() => setUploadOpen(false)}
          onUploaded={(newId) => { setUploadOpen(false); tc.reload(); setModelId(newId) }} />
      )}
    </div>
  )
}

function JobPanel({ id, onChanged, onResumed }) {
  const st = useApi(`/jobs/${id}`)
  const [lines, setLines] = React.useState([])
  const [metrics, setMetrics] = React.useState(null)
  const [resBatch, setResBatch] = React.useState('')
  const [resBusy, setResBusy] = React.useState(false)
  const [resErr, setResErr] = React.useState(null)
  const [exportOpen, setExportOpen] = React.useState(false)
  const live = st.data && (st.data.status === 'running' || st.data.status === 'queued')
  React.useEffect(() => {
    let stop = false
    const tick = async () => {
      try { const l = await api(`/jobs/${id}/log?tail=60`); if (!stop) setLines(l.lines) } catch { /* ignore */ }
      try { const m = await api(`/jobs/${id}/metrics`); if (!stop) setMetrics(m) } catch { /* ignore */ }
      if (!stop) st.reload()
    }
    tick()
    const t = setInterval(tick, live ? 2500 : 60000)
    return () => { stop = true; clearInterval(t) }
  }, [id, live])
  const [stopping, setStopping] = React.useState(false)
  const cancel = async () => {
    setStopping(true)
    try { await api(`/jobs/${id}/cancel`, { method: 'POST' }); st.reload(); onChanged() } catch { setStopping(false) }
  }
  const resume = async () => {
    setResErr(null); setResBusy(true)
    try {
      const body = resBatch ? { batch_size: Number(resBatch) } : {}
      const r = await api(`/jobs/${id}/resume`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
      })
      onResumed?.(r.id)
    } catch (e) { setResErr(e.message) } finally { setResBusy(false) }
  }
  if (!st.data) return <p className="muted">Đang tải job #{id}…</p>
  const j = st.data
  const mods = j.params?.modules ? Object.entries(j.params.modules).map(([k, v]) => `${v ? '🔓' : '🔒'}${k}`).join(' · ') : null
  const errMsg = j.result?.error || j.result?.error_hint
  const latestCkpt = j.last_checkpoint || (j.result?.checkpoints?.length ? j.result.checkpoints[j.result.checkpoints.length - 1] : null)
  return (
    <div className="panel" style={{ marginTop: 14 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
        <b>Job #{j.id} · {j.name}</b> <JobStatus s={j.status} />
        <span style={{ flex: 1 }} />
        {j.type === 'export_bundle' && j.status === 'succeeded' && j.result?.bundle && (
          <a className="btn sm primary" href={`/api/bundles/${encodeURIComponent(j.result.bundle)}/download`} download>
            ⬇ Download Bundle ({j.result.bundle}{j.result.size_bytes ? ` · ${bytes(j.result.size_bytes)}` : ''})
          </a>
        )}
        {j.type === 'train' && j.params?.run && latestCkpt && (
          <button className="btn sm primary" onClick={() => setExportOpen(true)}
            title="Export gói ONNX Bundle Schema 3 (.zip) rồi tải xuống">
            📦 Export Bundle ({latestCkpt})
          </button>
        )}
        {j.can_resume && (
          <>
            <label className="small muted">batch
              <input type="number" min={1} max={64} placeholder={String(j.params?.batch_size ?? 1)}
                value={resBatch} onChange={(e) => setResBatch(e.target.value)} style={{ width: 56, marginLeft: 4 }} />
            </label>
            <button className="btn sm primary" disabled={resBusy} onClick={resume}>
              {resBusy ? 'Đang gửi…' : `▶ Resume từ checkpoint-${j.last_checkpoint}`}
            </button>
          </>
        )}
        {(j.status === 'running' || j.status === 'queued') && (
          <button className="btn sm" disabled={stopping} onClick={cancel}
            title="Hoàn tất step hiện tại, lưu checkpoint để resume được rồi mới dừng">
            {stopping ? 'Đang lưu & dừng…' : (j.status === 'running' && j.params?.model === 'groot' ? 'Lưu & Dừng' : 'Huỷ')}
          </button>
        )}
      </div>
      {resErr && <div className="note bad">{resErr}</div>}
      <KV items={[
        ['Model / Mode', `${j.params?.model || '—'}${j.params?.mode_name ? ` · ${j.params.mode_name}` : ''}`],
        j.params?.gpu_id != null && ['GPU chạy', <code>GPU #{j.params.gpu_id}</code>],
        mods && ['Modules', mods],
        ['Steps / Batch', `${num(j.params?.steps)} / ${j.params?.batch_size ?? '—'}${j.params?.hyperparams?.grad_accum > 1 ? ` (×${j.params.hyperparams.grad_accum})` : ''}`],
        ['Tạo / bắt đầu / kết thúc', `${j.created || '—'} / ${j.started || '—'} / ${j.ended || '—'}`],
        ['Exit code', j.exit_code],
        ['Kết quả', j.result && (j.status === 'failed'
          ? <><span className="err"><b>Lỗi (exit {j.exit_code}):</b> {errMsg || 'xem chi tiết ở khung log bên dưới'}</span> · <Link to={`/runs/${j.params.run}`}>mở run</Link></>
          : <>{j.result.finished ? 'train xong' : 'chưa đủ step'} · checkpoint: {(j.result.checkpoints || []).join(', ') || 'không có'} · loss cuối {j.result.final_loss ?? '—'} · <Link to={`/runs/${j.params.run}`}>mở run</Link></>)],
        ['Log', j.log && <code>{j.log}</code>],
      ]} />
      {j.type === 'train' && <TrainingCharts data={metrics} live={live} showGpu gpuId={j.params?.gpu_id} />}
      <pre style={{ background: 'var(--bg)', border: '1px solid var(--line)', borderRadius: 8, padding: 10, maxHeight: 320, overflow: 'auto', fontSize: 12, margin: '10px 0 0', whiteSpace: 'pre-wrap' }}>
        {lines.length ? lines.join('\n') : '(chưa có log)'}
      </pre>
      {exportOpen && latestCkpt && (
        <ExportBundleModal
          model={{
            id: `${j.params.run}/${latestCkpt}`,
            run_id: j.params.run,
            checkpoint: latestCkpt,
            model_type: j.params.model,
            dataset_id: j.params.dataset,
          }}
          onClose={() => setExportOpen(false)}
        />
      )}
    </div>
  )
}

export default function Jobs() {
  const st = useApi('/jobs')
  const [sel, setSel] = React.useState(null)
  const prepDoneCount = (st.data || []).filter((j) => j.type === 'prepare_groot' && j.status === 'succeeded').length
  React.useEffect(() => {
    if (sel == null && st.data?.length) {
      const active = st.data.find((j) => j.status === 'running' || j.status === 'queued')
      setSel((active || st.data[0]).id)
    }
  }, [st.data && st.data.length])
  React.useEffect(() => {
    const busy = st.data && st.data.some((j) => j.status === 'running' || j.status === 'queued')
    const t = setInterval(st.reload, busy ? 3000 : 20000)
    return () => clearInterval(t)
  }, [st.data && st.data.length, st.data && st.data.map((j) => j.status).join()])
  return (
    <Page title="Jobs" sub="Chạy và theo dõi các job training ưu tiên bộ gốc (NVIDIA Isaac-GR00T, Physical-Intelligence/openpi, Xiaomi-Robotics-0, Stanford ACT, Hugging Face SmolVLA).">
      <NewTrain refreshToken={prepDoneCount} onStarted={(id) => { setSel(id); st.reload() }} />
      {sel ? <JobPanel id={sel} onChanged={st.reload} onResumed={(nid) => { setSel(nid); st.reload() }} /> : <LiveGpuChart active />}
      <h2>Lịch sử job</h2>
      <Load state={st}>{(rows) => (
        <Table empty="Chưa có job nào" rows={rows} onRow={(r) => setSel(r.id)} cols={[
          { h: '#', n: true, r: (r) => r.id },
          { h: 'Run', r: (r) => <code>{r.name}</code> },
          { h: 'Loại', r: (r) => r.type },
          { h: 'Trạng thái', r: (r) => <JobStatus s={r.status} /> },
          { h: 'Dataset', r: (r) => <code>{r.params.dataset}</code> },
          { h: 'Model / Mode / Step', r: (r) => `${r.params.model}${r.params.mode ? ` (${r.params.mode})` : ''} · ${num(r.params.steps)}` },
          { h: 'Bắt đầu', r: (r) => r.started || r.created },
          { h: 'Exit', n: true, r: (r) => r.exit_code ?? '—' },
        ]} />
      )}</Load>
    </Page>
  )
}
