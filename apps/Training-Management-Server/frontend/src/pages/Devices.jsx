import React from 'react'
import { api, bytes, useApi } from '../api.js'
import { Confirm, Field, Modal, wide } from '../forms.jsx'
import { Badge, Load, Page, Table } from '../ui.jsx'

const send = (path, body, method = 'POST') => api(path, { method, headers: { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) })
const STATE = { ready: 'ok', loading: 'warn', failed: 'bad', missing: 'bad', disabled: '' }
const GATE = { passed: ['ok', 'Gate 2 passed'], mismatch: ['bad', 'report không khớp'], missing: ['warn', 'chưa có report'] }

function DeviceForm({ device, onClose, onSaved }) {
  const editing = !!device
  const [f, setF] = React.useState({ id: device?.id || '', name: device?.name || '', url: device?.url || 'http://', robot_id: device?.robot_id || '', token: '', notes: device?.notes || '' })
  const [clearToken, setClearToken] = React.useState(false)
  const [err, setErr] = React.useState(null)
  const [busy, setBusy] = React.useState(false)
  const set = (k) => (e) => setF({ ...f, [k]: e.target.value })
  const save = async () => {
    setErr(null); setBusy(true)
    const body = { name: f.name, url: f.url, robot_id: f.robot_id || null, notes: f.notes || null }
    if (f.token) body.token = f.token
    else if (clearToken) body.token = ''
    try {
      if (editing) { await send(`/devices/${device.id}`, body, 'PUT'); onSaved(device.id) }
      else { const r = await send('/devices', { ...body, id: f.id }); onSaved(r.id) }
    } catch (e) { setErr(e.message) } finally { setBusy(false) }
  }
  return (
    <Modal title={editing ? `Sửa robot: ${device.name}` : 'Thêm robot'} onClose={onClose}>
      {!editing && <Field label="ID" required hint="Chữ thường, số, _ hoặc -."><input value={f.id} onChange={set('id')} style={wide} /></Field>}
      <Field label="Tên hiển thị" required><input value={f.name} onChange={set('name')} style={wide} /></Field>
      <Field label="URL của robot-agent" required hint="Địa chỉ HTTP(S) mà máy chạy studio với tới được, ví dụ http://jetson.local:8080 hoặc URL qua reverse proxy.">
        <input value={f.url} onChange={set('url')} style={wide} />
      </Field>
      <Field label="Token quản lý" hint={editing ? (device.has_token ? 'Đã lưu token. Để trống để giữ nguyên.' : 'Chưa có token.') : 'Giá trị VLA_MODEL_TOKEN của agent (nếu có đặt). Không hiển thị lại sau khi lưu.'}>
        <input type="password" autoComplete="new-password" value={f.token} onChange={set('token')} style={wide} />
        {editing && device.has_token && <label className="small"><input type="checkbox" checked={clearToken} onChange={(e) => setClearToken(e.target.checked)} /> Xóa token đã lưu</label>}
      </Field>
      <Field label="Ghi chú"><input value={f.notes} onChange={set('notes')} style={wide} /></Field>
      {err && <div className="note" style={{ borderColor: 'var(--bad)', background: 'var(--bad-soft)' }}>{err}</div>}
      <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end' }}>
        <button className="btn" onClick={onClose}>Hủy</button>
        <button className="btn primary" disabled={busy || !f.name || !f.url || (!editing && !f.id)} onClick={save}>{busy ? 'Đang lưu…' : 'Lưu'}</button>
      </div>
    </Modal>
  )
}

function DeployForm({ device, bundle, onClose, onDone }) {
  const [f, setF] = React.useState({ display_name: '', notes: '', enable: true, force: false })
  const [err, setErr] = React.useState(null)
  const [busy, setBusy] = React.useState(false)
  const gated = bundle.gate !== 'passed'
  const go = async () => {
    setErr(null); setBusy(true)
    try { await send(`/devices/${device.id}/models`, { bundle: bundle.name, ...f, display_name: f.display_name || null, notes: f.notes || null }); onDone() }
    catch (e) { setErr(e.message); setBusy(false) }
  }
  return (
    <Modal title={`Đưa ${bundle.id} ${bundle.version} lên ${device.name}`} onClose={() => !busy && onClose()}>
      <p className="small muted">{bundle.name} · {bytes(bundle.size_bytes)}. Bundle được kiểm tra, rồi stream thẳng sang robot; robot xác minh checksum trước khi cài. Có thể mất vài phút.</p>
      <Field label="Tên hiển thị"><input value={f.display_name} onChange={(e) => setF({ ...f, display_name: e.target.value })} style={wide} disabled={busy} /></Field>
      <Field label="Ghi chú"><input value={f.notes} onChange={(e) => setF({ ...f, notes: e.target.value })} style={wide} disabled={busy} /></Field>
      <label className="small" style={{ display: 'block', marginBottom: 8 }}><input type="checkbox" checked={f.enable} disabled={busy} onChange={(e) => setF({ ...f, enable: e.target.checked })} /> Nạp model sau khi cài</label>
      {gated && (
        <div className="note" style={{ borderColor: 'var(--warn)' }}>
          Chưa có report Gate 2 passed khớp bundle này (ADR-010: phải qua cổng 2 trước khi thử thật).
          <label style={{ display: 'block', marginTop: 6 }}><input type="checkbox" checked={f.force} disabled={busy} onChange={(e) => setF({ ...f, force: e.target.checked })} /> Vẫn đưa lên (override, được ghi log)</label>
        </div>
      )}
      {err && <div className="note" style={{ borderColor: 'var(--bad)', background: 'var(--bad-soft)' }}>{err}</div>}
      <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end' }}>
        <button className="btn" disabled={busy} onClick={onClose}>Hủy</button>
        <button className="btn primary" disabled={busy || (gated && !f.force)} onClick={go}>{busy ? 'Đang tải lên…' : 'Đưa lên robot'}</button>
      </div>
    </Modal>
  )
}

function TestPanel({ device, models }) {
  const ready = models.filter((m) => m.status === 'ready')
  const [key, setKey] = React.useState('')
  const [task, setTask] = React.useState('Pick up the red cube.')
  const [running, setRunning] = React.useState(false)
  const [result, setResult] = React.useState(null)
  const chosen = key || ready[0]?.key || ''
  const run = async () => {
    setRunning(true); setResult(null)
    try { const r = await send(`/devices/${device.id}/command`, { profile_id: chosen, task }); setResult({ ok: `Đã gửi ${r.publishedSteps} bước chuyển động.` }) }
    catch (e) { setResult({ err: e.message }) } finally { setRunning(false) }
  }
  const stop = () => send(`/devices/${device.id}/stop`).catch((e) => setResult({ err: e.message }))
  return (
    <div className="panel" style={{ marginTop: 16 }}>
      <b>Thử model trên robot</b>
      <p className="small muted">Chọn model đang sẵn sàng rồi gửi lệnh. Robot có thể chuyển động thật hoặc trong sim; đảm bảo vùng làm việc an toàn.</p>
      {!ready.length ? <p className="muted">Chưa có model nào sẵn sàng.</p> : (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 2fr auto', gap: 12, alignItems: 'end' }}>
          <Field label="Model">
            <select value={chosen} onChange={(e) => setKey(e.target.value)} style={wide} disabled={running}>
              {ready.map((m) => <option key={m.key} value={m.key}>{m.displayName || m.profileId} · {m.version}</option>)}
            </select>
          </Field>
          <Field label="Lệnh"><input value={task} onChange={(e) => setTask(e.target.value)} style={wide} disabled={running} maxLength={2048} /></Field>
          <div style={{ display: 'flex', gap: 8, marginBottom: 12 }}>
            <button className="btn primary" disabled={running || !task.trim()} onClick={run}>{running ? 'Đang chạy…' : 'Chạy'}</button>
            {running && <button className="btn" onClick={stop}>Dừng</button>}
          </div>
        </div>
      )}
      {result?.ok && <div className="note">{result.ok}</div>}
      {result?.err && <div className="note" style={{ borderColor: 'var(--bad)', background: 'var(--bad-soft)' }}>{result.err}</div>}
    </div>
  )
}

function DeviceDetail({ device, onEdit, onDelete }) {
  const status = useApi(`/devices/${device.id}/status`)
  const models = useApi(`/devices/${device.id}/models`)
  const bundles = useApi('/bundles')
  const [deploy, setDeploy] = React.useState(null)
  const [del, setDel] = React.useState(null)
  const [err, setErr] = React.useState(null)
  const [busy, setBusy] = React.useState(false)
  const online = status.data?.online
  React.useEffect(() => {
    if (!models.data?.some((m) => m.status === 'loading')) return
    const t = setTimeout(models.reload, 3000)
    return () => clearTimeout(t)
  }, [models.data])
  const act = async (fn) => { setErr(null); setBusy(true); try { await fn(); models.reload() } catch (e) { setErr(e.message) } finally { setBusy(false) } }
  const upload = (e) => {
    const file = e.target.files[0]; e.target.value = ''
    if (file) act(async () => { await api(`/bundles/${encodeURIComponent(file.name)}`, { method: 'PUT', body: file }); bundles.reload() })
  }
  return (
    <div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, margin: '8px 0' }}>
        <b style={{ fontSize: 16 }}>{device.name}</b>
        {status.data ? <Badge kind={online ? 'ok' : 'bad'}>{online ? 'online' : 'offline'}</Badge> : <span className="muted small">đang kiểm tra…</span>}
        {online && <span className="small muted">robot_id: {status.data.robotId}</span>}
        <span style={{ flex: 1 }} />
        <button className="btn sm" onClick={() => { status.reload(); models.reload() }}>Làm mới</button>
        <button className="btn sm" onClick={onEdit}>Sửa</button>
        <button className="btn sm" onClick={onDelete}>Xóa</button>
      </div>
      {status.data && !online && <div className="note" style={{ borderColor: 'var(--bad)' }}>{status.data.error}</div>}
      {err && <div className="note" style={{ borderColor: 'var(--bad)', background: 'var(--bad-soft)' }}>{err}</div>}

      <h3>Model trên robot</h3>
      {models.error ? <p className="muted">{String(models.error.message)}</p> : (
        <Load state={models}>{(rows) => (
          <Table rows={rows} empty="Robot chưa có model nào" cols={[
            { h: 'Model', r: (m) => <><b>{m.displayName || m.profileId}</b>{m.displayName && <div className="muted small">{m.profileId}</div>}</> },
            { h: 'Version', r: (m) => m.version },
            { h: 'Họ', r: (m) => m.family },
            { h: 'Trạng thái', r: (m) => <><Badge kind={STATE[m.status]}>{m.status}</Badge>{m.error && <div className="muted small" title={m.error}>{m.error.slice(0, 100)}</div>}</> },
            { h: 'Dung lượng', n: true, r: (m) => bytes(m.sizeBytes) },
            { h: '', r: (m) => (
              <span style={{ display: 'flex', gap: 6 }}>
                <button className="btn sm" disabled={busy || m.status === 'missing'} onClick={() => act(() => send(`/devices/${device.id}/models/${m.id}`, { isEnabled: !m.isEnabled }, 'PUT'))}>{m.isEnabled ? 'Tắt' : m.status === 'failed' ? 'Thử lại' : 'Bật'}</button>
                <button className="btn sm" disabled={busy} onClick={() => setDel(m)}>Xóa</button>
              </span>) },
          ]} />
        )}</Load>
      )}
      {online && models.data && <TestPanel device={device} models={models.data} />}

      <div style={{ display: 'flex', alignItems: 'center', marginTop: 20 }}>
        <h3 style={{ flex: 1, margin: 0 }}>Bundle sẵn sàng để đưa lên</h3>
        <label className="btn sm" style={{ cursor: 'pointer' }}>Tải bundle .zip lên studio<input type="file" accept=".zip" hidden onChange={upload} /></label>
      </div>
      <p className="small muted">Bundle xuất bởi scripts/export_bundle.py, đặt trong thư mục bundles/ của studio (kèm &lt;tên&gt;.gate.json từ cổng 2).</p>
      <Load state={bundles}>{(rows) => (
        <Table rows={rows.map((b) => ({ ...b, id: b.name }))} empty="Chưa có bundle. Tải file .zip lên hoặc chép vào thư mục bundles/." cols={[
          { h: 'File', r: (b) => b.name },
          { h: 'Model', r: (b) => (b.valid ? `${b.id} ${b.version}` : <span className="err">{b.error}</span>) },
          { h: 'Robot', r: (b) => b.robot_id || '—' },
          { h: 'Gate 2', r: (b) => (b.valid ? <Badge kind={GATE[b.gate][0]}>{GATE[b.gate][1]}</Badge> : '—') },
          { h: 'Dung lượng', n: true, r: (b) => bytes(b.size_bytes) },
          { h: '', r: (b) => (
            <span style={{ display: 'flex', gap: 6 }}>
              <button className="btn sm primary" disabled={!online || !b.valid || (device.robot_id && b.robot_id !== device.robot_id)} onClick={() => setDeploy(b)}>Đưa lên robot</button>
              <a className="btn sm" href={`/api/bundles/${encodeURIComponent(b.name)}/download`} download>⬇ Tải về</a>
              <button className="btn sm" onClick={() => act(async () => { await api(`/bundles/${encodeURIComponent(b.name)}`, { method: 'DELETE' }); bundles.reload() })}>Xóa file</button>
            </span>) },
        ]} />
      )}</Load>
      {deploy && <DeployForm device={device} bundle={deploy} onClose={() => setDeploy(null)} onDone={() => { setDeploy(null); models.reload() }} />}
      {del && (
        <Confirm title="Xóa model khỏi robot" danger confirmText="Xóa" onClose={() => setDel(null)} busy={busy}
          onConfirm={async () => { await act(() => send(`/devices/${device.id}/models/${del.id}`, undefined, 'DELETE')); setDel(null) }}>
          Xóa <b>{del.key}</b> và file của nó khỏi {device.name}? Không hoàn tác; có thể đưa lại từ bundle.
        </Confirm>
      )}
    </div>
  )
}

export default function Devices() {
  const list = useApi('/devices')
  const [sel, setSel] = React.useState(null)
  const [form, setForm] = React.useState(null)   // 'new' | device
  const [del, setDel] = React.useState(null)
  const [busy, setBusy] = React.useState(false)
  const [err, setErr] = React.useState(null)
  return (
    <Page title="Robot thiết bị" sub="Quản lý robot-agent và model VLA trên từng robot: đưa bundle lên qua HTTP, bật/tắt, xóa và thử lệnh."
      actions={<button className="btn primary" onClick={() => setForm('new')}>Thêm robot</button>}>
      <Load state={list}>{(rows) => {
        const device = rows.find((d) => d.id === sel) || rows[0]
        return (
          <>
            {!rows.length && <div className="panel empty">Chưa có robot nào. Bấm “Thêm robot” và nhập URL của robot-agent.</div>}
            {rows.length > 1 && (
              <div style={{ display: 'flex', gap: 8, margin: '8px 0' }}>
                {rows.map((d) => <button key={d.id} className={'btn' + (d.id === device.id ? ' primary' : '')} onClick={() => setSel(d.id)}>{d.name}</button>)}
              </div>
            )}
            {device && <DeviceDetail key={device.id} device={device} onEdit={() => setForm(device)} onDelete={() => setDel(device)} />}
          </>
        )
      }}</Load>
      {form && <DeviceForm device={form === 'new' ? null : form} onClose={() => setForm(null)} onSaved={(id) => { setForm(null); setSel(id); list.reload() }} />}
      {del && (
        <Confirm title="Xóa robot khỏi studio" danger confirmText="Xóa" busy={busy} error={err} onClose={() => setDel(null)}
          onConfirm={async () => {
            setBusy(true); setErr(null)
            try { await api(`/devices/${del.id}`, { method: 'DELETE' }); setDel(null); setSel(null); list.reload() } catch (e) { setErr(e.message) } finally { setBusy(false) }
          }}>
          Chỉ bỏ <b>{del.name}</b> khỏi danh sách của studio; model trên robot không bị xóa.
        </Confirm>
      )}
    </Page>
  )
}
