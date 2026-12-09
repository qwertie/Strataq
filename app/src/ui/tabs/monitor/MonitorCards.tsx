import { type EngineStats } from '../../../base/engine-types.ts';
import { formatNumber } from '../../../base/format.ts';
import { type GpuReading, type HardwareHistory, type HardwareReading } from '../../../base/hardware-types.ts';
import { type RequestSummary } from '../../../base/monitor-types.ts';
import { LiveTip } from '../../common/LiveTip.tsx';
import { Sparkline } from '../../common/Sparkline.tsx';
import { t } from '../../i18n.ts';
import { describeDecode, describePrefill, sumSpeeds, type SideLine } from './speed-figures.ts';

const GIB = 2 ** 30;

/** The Monitor tab's cards: the model's generation and prompt-reading speeds, and the GPUs', transfers',
 *  processors' and disks' readings, each with a chart of the last minute. `history`: the engine's STATS lines,
 *  oldest first; `active`: the requests in progress; `rowsSetting`: the live setting of rows per step;
 *  `hardware`: GET /api/hardware's readings. */
export function MonitorCards(p: { history: readonly EngineStats[]; active: readonly RequestSummary[];
    rowsSetting?: number; hardware?: HardwareHistory }) {
    const sums = sumSpeeds(p.history);
    const generating = p.active.some(r => r.state === 'generating');
    const reading = p.active.some(r => r.state === 'reading');
    const readings = p.hardware?.readings ?? [], gpus = readings.at(-1)?.gpus ?? [];
    const several = gpus.length > 1;
    /** Gets each card's figure in `gpus` as "GPU 0 37% · GPU 1 12%". */
    const perGpu = (format: (g: GpuReading) => string) => gpus.map(g => `GPU ${g.device} ${format(g)}`).join(' · ');
    const power = sumGpus(gpus, 'power'), powerLimit = sumGpus(gpus, 'power_limit');
    const memorySize = sumGpus(gpus, 'memory_size'), shared = sumGpus(gpus, 'shared_used');
    const disk = readings.at(-1)?.disk_read;

    return (
        <div className="cards">
            <SpeedCard label={t('Generation')} running={generating} digits={1}
                now={sums.generation.ratio('tokens', 'seconds', false)}
                recent={sums.generation.ratio('tokens', 'seconds', true)}
                side={describeDecode(sums.decode, !generating, p.rowsSetting)}
                series={getRates(p.history, (a, b) => produced(b) - produced(a))}/>
            <SpeedCard label={t('Prompt reading')} running={reading} digits={0}
                now={sums.prefill.ratio('tokens', 'ms', false, 1000)}
                recent={sums.prefill.ratio('tokens', 'ms', true, 1000)}
                side={describePrefill(p.active, sums.prefill, reading)}
                series={getRates(p.history, (a, b) => (b.prefill?.tokens ?? 0) - (a.prefill?.tokens ?? 0))}/>
            <MetricCard label="GPU" value={average(gpus.map(g => g.load))} unit="%" max={100}
                tip={t('GPU load: the share of the time the GPU was busy')}
                sub={several ? perGpu(g => g.load == null ? '–' : `${formatNumber(g.load)}%`)
                    : gpus[0]?.name ?? (p.hardware?.note ? t('not available') : '')}
                subTip={p.hardware?.note}
                side={gpus.filter(g => g.temperature != null).map(g => [`${several ? `GPU ${g.device} ` : ''}`
                    + `${formatNumber(g.temperature)} °C`, t('Temperature')] as SideLine)}
                series={readings.map(r => average(r.gpus.map(g => g.load)))}/>
            <MetricCard label="VRAM" value={divide(sumGpus(gpus, 'memory_used'), GIB)} digits={1}
                unit={memorySize ? `/ ${formatNumber(memorySize / GIB)} GiB` : 'GiB'}
                sub={several ? perGpu(g => `${formatNumber(divide(g.memory_used, GIB), 1)} GiB`)
                    : shared ? t('{n} GiB of RAM too', { n: formatNumber(shared / GIB, 1) }) : ''}
                tip={t('The GPU memory all programs use')}
                subTip={shared ? t('System RAM the GPU holds (shared GPU memory)') : undefined}
                series={readings.map(r => divide(sumGpus(r.gpus, 'memory_used'), GIB))} max={divide(memorySize, GIB)}/>
            <MetricCard label={t('Power')} value={power} unit="W" max={powerLimit}
                sub={powerLimit ? t('of {n} W limit', { n: formatNumber(powerLimit) }) : ''}
                series={readings.map(r => sumGpus(r.gpus, 'power'))}/>
            <TransfersCard gpus={gpus} readings={readings} history={p.history}
                experts={sums.moved.ratio('experts', 'seconds', false)}
                engineBytes={sums.moved.ratio('bytes', 'seconds', false)}/>
            <MetricCard label="CPU" value={readings.at(-1)?.cpu} unit="%" max={100}
                series={readings.map(r => r.cpu)}/>
            <MetricCard label={t('Disk read')} value={divide(disk, disk != null && disk >= 1e9 ? 1e9 : 1e6)}
                digits={disk != null && disk >= 1e9 ? 2 : 0} unit={disk != null && disk >= 1e9 ? 'GB/s' : 'MB/s'}
                series={readings.map(r => divide(r.disk_read, 1e6))}/>
        </div>);
}

/** A speed card: the recent average while its work runs (`running`), with the live speed (`now`) below it, or the
 *  recent average in grey while it does not. */
function SpeedCard(p: { label: string; running: boolean; now?: number; recent?: number; digits: number;
    side: SideLine[]; series: (number | undefined)[] }) {
    const [value, sub] = p.running
        ? [p.recent ?? p.now, p.now == null ? '' : t('Now: {n} tokens/sec', { n: formatNumber(p.now, p.digits) })]
        : [p.recent, p.recent == null ? '' : t('Recent average')];
    return <MetricCard label={p.label} value={value} digits={p.digits} unit="t/s" sub={sub} idle={!p.running}
        side={p.side} series={p.series}/>;
}

/** The Transfers card: the traffic between RAM and the GPUs, from the driver's PCIe counters where it has them
 *  (NVIDIA's), else as the engine counts it (`engineBytes`, bytes per second), with the experts sent per second
 *  (`experts`) on the right. */
function TransfersCard(p: { gpus: GpuReading[]; readings: HardwareReading[]; history: readonly EngineStats[];
    experts?: number; engineBytes?: number }) {
    const fromDriver = p.gpus.some(g => g.to_gpu != null);
    const traffic = (g: GpuReading) => g.to_gpu == null && g.from_gpu == null ? undefined
        : (g.to_gpu ?? 0) + (g.from_gpu ?? 0);
    const links = [...new Set(p.gpus.map(describeLink).filter(Boolean))];
    const describeCard = (g: GpuReading) => [`GPU ${g.device}: ${g.name ?? t('unknown card')}`
        + (describeLink(g) ? ` · ${describeLink(g)}` : ''),
        t('To GPU {to} MB/s, from GPU {from} MB/s', { to: formatNumber(divide(g.to_gpu, 1e6)),
            from: formatNumber(divide(g.from_gpu, 1e6)) }),
        t('Read from the driver\'s PCIe counters')].join('\n');
    return <MetricCard label={t('Transfers')} unit="MB/s"
        value={divide(fromDriver ? sumOf(p.gpus.map(traffic)) : p.engineBytes, 1e6)}
        sub={links.join(' · ')}
        tip={fromDriver ? t('Both ways, all cards together, including other programs\' traffic')
            : t('Both ways, all cards together, as the engine counts its own copies')}
        side={[
            ...p.experts == null ? [] : [[t('{n} experts/s', { n: formatNumber(p.experts, p.experts < 10 ? 1 : 0) }),
                t('Experts sent from RAM to the GPUs each second, all cards together: copied into their memory, or '
                    + 'read by them over PCIe. An expert sent again counts again.', 'monitor.experts-sent-help')]
            ] as SideLine[],
            ...fromDriver && p.gpus.length > 1 ? p.gpus.map(g => [`${formatNumber(divide(traffic(g), 1e6))} MB/s`,
                describeCard(g)] as SideLine) : []]}
        subTip={fromDriver && p.gpus.length === 1 ? describeCard(p.gpus[0]) : undefined}
        series={fromDriver ? p.readings.map(r => divide(sumOf(r.gpus.map(traffic)), 1e6))
            : getRates(p.history, (a, b) => getEngineBytes(b) - getEngineBytes(a)).map(v => divide(v, 1e6))}/>;
}

/** One Monitor card: `label`; a figure with `digits` decimals and its `unit`, grey when `idle` (a past average),
 *  with `sub` below it; the `side` figures on the right, faded when `idle`; and a chart of `series`, scaled to at
 *  least `max`. `tip` and `subTip` explain the figure and the line below it. */
function MetricCard(p: { label: string; value?: number; digits?: number; unit: string; sub?: string; tip?: string;
    subTip?: string; idle?: boolean; side?: SideLine[]; series: (number | undefined)[]; max?: number }) {
    return (
        <div className="card metric-card">
            <div>
                <div className="muted small">{p.label}</div>
                <LiveTip className={`card-value${p.idle ? ' is-idle' : ''}`} tip={p.tip}>
                    {formatNumber(p.value, p.digits)} <span className="unit">{p.unit}</span>
                </LiveTip>
                <LiveTip className="muted small" tip={p.subTip}>{p.sub || ' '}</LiveTip>
            </div>
            <div className={`metric-side${p.idle ? ' is-idle' : ''}`}>
                {p.side?.map(([text, tip], i) => <LiveTip key={i} tip={tip}>{text}</LiveTip>)}
            </div>
            <Sparkline values={p.series} max={p.max}/>
        </div>);
}

/** Gets the rate of `count` between each pair of the last minute's STATS lines, per second. */
function getRates(history: readonly EngineStats[], count: (a: EngineStats, b: EngineStats) => number) {
    const minute = history.slice(-61);
    return minute.slice(1).map((b, i) => {
        const seconds = b.seconds - minute[i].seconds;
        return seconds > 0 ? count(minute[i], b) / seconds : undefined;
    });
}

/** Gets the tokens the model wrote so far: one per conversation per step, and the guesses it kept. */
function produced(s: EngineStats) {
    return (s.decode?.conversations ?? 0) + (s.decode?.kept ?? 0);
}

function getEngineBytes(s: EngineStats) {
    return (s.gpus ?? []).reduce((sum, g) => sum + g.to_gpu + g.from_gpu, 0);
}

/** Gets a card's PCIe link, "Gen4 x16", with what it runs at now when that is less; "" when unknown. */
function describeLink(g: GpuReading) {
    const link = (gen?: number, width?: number) => gen ? `Gen${gen}${width ? ` x${width}` : ''}` : '';
    const max = link(g.pcie_gen_max ?? g.pcie_gen, g.pcie_width_max ?? g.pcie_width);
    const now = link(g.pcie_gen, g.pcie_width);
    return now && now !== max ? `${max} (${t('now {link}', { link: now })})` : max;
}

/** Gets the total of a field over the cards that have it; undefined when none has it. */
function sumGpus(gpus: readonly GpuReading[], field: 'power' | 'power_limit' | 'memory_used' | 'memory_size'
    | 'shared_used') {
    return sumOf(gpus.map(g => g[field]));
}

function sumOf(values: (number | undefined)[]) {
    const known = values.filter(v => v != null);
    return known.length ? known.reduce((a, b) => a + b, 0) : undefined;
}

function average(values: (number | undefined)[]) {
    const known = values.filter(v => v != null);
    return known.length ? known.reduce((a, b) => a + b, 0) / known.length : undefined;
}

function divide(n: number | undefined, by: number | undefined) {
    return n == null || !by ? undefined : n / by;
}
