import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertCircle,
  Award,
  CheckCircle,
  Clock,
  Cpu,
  Download,
  Loader,
  Server,
  Upload,
  Wifi,
  WifiOff,
  XCircle,
} from 'lucide-react';

const API_BASE: string =
  (import.meta.env.VITE_API_BASE as string | undefined) || 'http://localhost:8000';
const WS_URL = `${API_BASE.replace(/^http/, 'ws')}/ws`;

interface JobParam {
  key: string;
  label: string;
  type: 'text' | 'number' | 'select' | 'boolean' | string;
  default?: string | number | boolean;
  required?: boolean;
  options?: string[];
  min?: number;
  max?: number;
}

interface JobTypeSchema {
  job_type?: string;
  name: string;
  description: string;
  file_label?: string;
  params: JobParam[];
}

interface MLTrial {
  trial_id: number;
  hyperparams: Record<string, unknown>;
  score: number;
  metric_name: string;
  cv_std?: number;
  elapsed_sec?: number;
  artifact_key?: string;
}

interface Job {
  job_type: string;
  status?: string;
  error?: string;
  total_tasks?: number;
  completed_tasks?: number;
  map_results?: string[];
  results?: string[];
  cracked_password?: string | null;
  task_mode?: string;
  metric_name?: string;
  trials?: MLTrial[];
  best_trial?: MLTrial | null;
}

interface WorkerCapabilities {
  cpus: number;
  ram_gb: number;
  gpus: number;
  gpu_names?: string[];
}

interface WorkerInfo {
  worker_id: string;
  name: string;
  capabilities: WorkerCapabilities;
  status: string;
  active_task_id?: string | null;
  registered_at: string;
  last_heartbeat: string;
}

interface SnapshotPayload {
  queued_tasks_count?: number;
  assigned_tasks_count?: number;
  job_status?: Record<string, Job>;
  workers?: Record<string, WorkerInfo>;
  plugins?: Record<string, JobTypeSchema>;
}

const FALLBACK_JOB_TYPES: Record<string, JobTypeSchema> = {
  sort_map: {
    name: 'Distributed Sort',
    description: 'Sort large text files using MapReduce across workers',
    file_label: 'Text File (.txt)',
    params: [{ key: 'num_chunks', label: 'Number of Chunks', type: 'number', default: 4 }],
  },
  hashcat_crack: {
    name: 'Password Cracking',
    description: 'Crack password hashes using distributed Hashcat containers',
    file_label: 'Wordlist (.txt)',
    params: [
      { key: 'target_hash', label: 'Target Hash', type: 'text', required: true },
      { key: 'hash_mode', label: 'Hash Mode', type: 'text', default: '0' },
      { key: 'num_chunks', label: 'Number of Chunks', type: 'number', default: 5 },
      { key: 'requires_gpu', label: 'Require GPU Workers', type: 'boolean', default: false },
    ],
  },
  ml_train: {
    name: 'ML Hyperparameter Sweep',
    description: 'Fan out scikit-learn hyperparameter trials across workers and select the best model',
    file_label: 'Training Dataset (.csv)',
    params: [
      {
        key: 'task_mode',
        label: 'Task Mode',
        type: 'select',
        default: 'classification',
        options: ['classification', 'regression'],
      },
      {
        key: 'model_family',
        label: 'Model Family',
        type: 'select',
        default: 'auto',
        options: ['auto', 'random_forest', 'linear', 'mlp'],
      },
      { key: 'num_trials', label: 'Number of Trials', type: 'number', default: 4 },
      { key: 'cv_folds', label: 'CV Folds', type: 'number', default: 3 },
      { key: 'target_column', label: 'Target Column (blank = last)', type: 'text', default: '' },
      { key: 'requires_gpu', label: 'Require GPU Workers', type: 'boolean', default: false },
    ],
  },
};

function buildDownloadUrl(objectKey: string): string {
  const encodedPath = objectKey
    .split('/')
    .map((seg) => encodeURIComponent(seg))
    .join('/');
  return `${API_BASE}/download/${encodedPath}`;
}

function formatHeartbeatAge(isoTimestamp: string): string {
  const diffSec = Math.max(0, Math.floor((Date.now() - Date.parse(isoTimestamp)) / 1000));
  if (Number.isNaN(diffSec)) return 'unknown';
  if (diffSec < 60) return `${diffSec}s ago`;
  return `${Math.floor(diffSec / 60)}m ago`;
}

const CrowdComputeApp: React.FC = () => {
  const [jobTypes, setJobTypes] = useState<Record<string, JobTypeSchema>>(FALLBACK_JOB_TYPES);
  const [jobs, setJobs] = useState<Record<string, Job>>({});
  const [workers, setWorkers] = useState<Record<string, WorkerInfo>>({});
  const [queuedCount, setQueuedCount] = useState<number>(0);
  const [assignedCount, setAssignedCount] = useState<number>(0);
  const [wsConnected, setWsConnected] = useState<boolean>(false);

  const [selectedJobType, setSelectedJobType] = useState<string>('sort_map');
  const [file, setFile] = useState<File | null>(null);
  const [params, setParams] = useState<Record<string, string>>({});
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [error, setError] = useState<string>('');
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    let cancelled = false;

    const loadInitial = async () => {
      try {
        const [pluginsResp, tasksResp] = await Promise.all([
          fetch(`${API_BASE}/plugins`),
          fetch(`${API_BASE}/tasks`),
        ]);
        if (!cancelled && pluginsResp.ok) {
          const pData = (await pluginsResp.json()) as { plugins?: Record<string, JobTypeSchema> };
          if (pData.plugins && Object.keys(pData.plugins).length > 0) {
            setJobTypes(pData.plugins);
          }
        }
        if (!cancelled && tasksResp.ok) {
          const tData = (await tasksResp.json()) as SnapshotPayload;
          setJobs(tData.job_status || {});
          setWorkers(tData.workers || {});
          setQueuedCount(tData.queued_tasks_count ?? 0);
          setAssignedCount(tData.assigned_tasks_count ?? 0);
        }
      } catch (err) {
        console.error('Initial coordinator fetch failed:', err);
      }
    };

    void loadInitial();

    let ws: WebSocket | null = null;
    let reconnectTimer: number | undefined;
    let retryDelay = 1000;

    const connectWs = () => {
      if (cancelled) return;
      ws = new WebSocket(WS_URL);

      ws.onopen = () => {
        if (!cancelled) {
          setWsConnected(true);
          retryDelay = 1000;
        }
      };

      ws.onmessage = (event: MessageEvent<string>) => {
        if (cancelled) return;
        try {
          const msg = JSON.parse(event.data) as { type: string; data?: SnapshotPayload };
          if (msg.data) {
            if (msg.data.job_status) setJobs(msg.data.job_status);
            if (msg.data.workers) setWorkers(msg.data.workers);
            if (typeof msg.data.queued_tasks_count === 'number') {
              setQueuedCount(msg.data.queued_tasks_count);
            }
            if (typeof msg.data.assigned_tasks_count === 'number') {
              setAssignedCount(msg.data.assigned_tasks_count);
            }
            if (msg.data.plugins && Object.keys(msg.data.plugins).length > 0) {
              setJobTypes(msg.data.plugins);
            }
          }
        } catch (err) {
          console.error('Invalid WebSocket payload:', err);
        }
      };

      ws.onclose = () => {
        if (cancelled) return;
        setWsConnected(false);
        reconnectTimer = window.setTimeout(() => {
          retryDelay = Math.min(retryDelay * 2, 5000);
          connectWs();
        }, retryDelay);
      };

      ws.onerror = () => {
        ws?.close();
      };
    };

    connectWs();

    return () => {
      cancelled = true;
      if (reconnectTimer !== undefined) {
        window.clearTimeout(reconnectTimer);
      }
      ws?.close();
    };
  }, []);

  const currentJobSchema = jobTypes[selectedJobType] || Object.values(jobTypes)[0];

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>): void => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
      setError('');
    }
  };

  const handleParamChange = (key: string, value: string): void => {
    setParams((prev) => ({ ...prev, [key]: value }));
  };

  const handleSubmit = async (): Promise<void> => {
    if (!file) {
      setError('Please select a file');
      return;
    }

    for (const param of currentJobSchema.params) {
      const value = params[param.key] ?? (param.default !== undefined ? String(param.default) : '');
      if (param.required && !value.trim()) {
        setError(`${param.label} is required`);
        return;
      }
    }

    setSubmitting(true);
    setError('');

    try {
      const formData = new FormData();
      formData.append('file', file);

      currentJobSchema.params.forEach((param) => {
        const val = params[param.key] ?? (param.default !== undefined ? String(param.default) : '');
        if (val !== '') {
          formData.append(param.key, val);
        }
      });

      const response = await fetch(`${API_BASE}/submit-job/${selectedJobType}`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errorData = (await response.json()) as { detail?: string };
        throw new Error(errorData.detail || 'Failed to submit job');
      }

      await response.json();
      setFile(null);
      setParams({});
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

  const getDisplayStatus = (job: Job): string => {
    if (job.status) return job.status;
    if (job.job_type === 'sort') {
      return job.completed_tasks !== undefined &&
        job.total_tasks !== undefined &&
        job.completed_tasks < job.total_tasks
        ? 'mapping'
        : 'reducing';
    }
    return 'running';
  };

  const renderStatusIcon = (status: string): React.ReactElement => {
    if (status === 'completed' || status === 'cracked') {
      return <CheckCircle className="w-5 h-5 text-green-500" />;
    }
    if (status === 'failed') {
      return <XCircle className="w-5 h-5 text-red-500" />;
    }
    if (status === 'running' || status === 'mapping' || status === 'reducing') {
      return <Loader className="w-5 h-5 text-blue-500 animate-spin" />;
    }
    return <Clock className="w-5 h-5 text-gray-400" />;
  };

  const getStatusCardClass = (status: string): string => {
    if (status === 'completed' || status === 'cracked') return 'bg-green-50 border-green-200';
    if (status === 'failed') return 'bg-red-50 border-red-200';
    if (status === 'running' || status === 'mapping' || status === 'reducing') {
      return 'bg-blue-50 border-blue-200';
    }
    return 'bg-gray-50 border-gray-200';
  };

  const workerList = Object.values(workers);
  const onlineWorkersCount = workerList.filter((w) => w.status !== 'offline').length;
  const jobEntries = Object.entries(jobs).reverse();

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
      <div className="container mx-auto px-4 py-8 max-w-7xl">
        {/* Header */}
        <div className="flex flex-col md:flex-row md:items-center md:justify-between mb-8 gap-4">
          <div>
            <div className="flex items-center">
              <Activity className="w-10 h-10 text-purple-400 mr-3" />
              <h1 className="text-4xl font-bold text-white">CrowdCompute</h1>
            </div>
            <p className="text-purple-300 mt-1">
              Redis-Backed Distributed Compute &amp; ML Orchestrator
            </p>
          </div>

          <div
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-full text-sm font-semibold ${
              wsConnected
                ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                : 'bg-amber-500/20 text-amber-300 border border-amber-500/40'
            }`}
          >
            {wsConnected ? <Wifi className="w-4 h-4" /> : <WifiOff className="w-4 h-4" />}
            {wsConnected ? 'Live (WebSocket)' : 'Reconnecting...'}
          </div>
        </div>

        {/* Cluster Metrics Bar */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8">
          <div className="bg-white/10 backdrop-blur border border-white/10 rounded-xl p-4 text-white">
            <p className="text-xs uppercase tracking-wider text-purple-200">Online Workers</p>
            <p className="text-2xl font-bold mt-1">
              {onlineWorkersCount} <span className="text-sm font-normal text-purple-300">/ {workerList.length}</span>
            </p>
          </div>
          <div className="bg-white/10 backdrop-blur border border-white/10 rounded-xl p-4 text-white">
            <p className="text-xs uppercase tracking-wider text-purple-200">Queued Tasks</p>
            <p className="text-2xl font-bold mt-1">{queuedCount}</p>
          </div>
          <div className="bg-white/10 backdrop-blur border border-white/10 rounded-xl p-4 text-white">
            <p className="text-xs uppercase tracking-wider text-purple-200">Running Leases</p>
            <p className="text-2xl font-bold mt-1">{assignedCount}</p>
          </div>
          <div className="bg-white/10 backdrop-blur border border-white/10 rounded-xl p-4 text-white">
            <p className="text-xs uppercase tracking-wider text-purple-200">Total Jobs</p>
            <p className="text-2xl font-bold mt-1">{jobEntries.length}</p>
          </div>
        </div>

        <div className="grid lg:grid-cols-3 gap-8">
          {/* Job Submission Panel */}
          <div className="bg-white rounded-2xl shadow-2xl p-6">
            <h2 className="text-xl font-bold text-gray-800 mb-5 flex items-center">
              <Upload className="w-5 h-5 mr-2 text-purple-600" />
              Submit New Job
            </h2>

            <div className="space-y-4">
              <div>
                <label className="block text-sm font-semibold text-gray-700 mb-1">
                  Job Type
                </label>
                <select
                  value={selectedJobType}
                  onChange={(e) => {
                    setSelectedJobType(e.target.value);
                    setParams({});
                  }}
                  className="w-full px-3 py-2.5 border-2 border-gray-200 rounded-lg focus:border-purple-500 focus:outline-none text-gray-800"
                >
                  {Object.entries(jobTypes).map(([key, schema]) => (
                    <option key={key} value={key}>
                      {schema.name}
                    </option>
                  ))}
                </select>
                <p className="text-xs text-gray-500 mt-1.5">{currentJobSchema.description}</p>
              </div>

              <div>
                <label className="block text-sm font-semibold text-gray-700 mb-1">
                  {currentJobSchema.file_label || 'Upload File'}
                </label>
                <input
                  ref={fileInputRef}
                  type="file"
                  onChange={handleFileChange}
                  className="w-full px-3 py-2 border-2 border-gray-200 rounded-lg text-sm text-gray-700 file:mr-3 file:py-1.5 file:px-3 file:rounded-full file:border-0 file:text-xs file:font-semibold file:bg-purple-50 file:text-purple-700 hover:file:bg-purple-100"
                />
                {file && <p className="text-xs text-green-600 mt-1">Selected: {file.name}</p>}
              </div>

              {currentJobSchema.params.map((param) => {
                const rawVal =
                  params[param.key] ??
                  (param.default !== undefined ? String(param.default) : '');

                if (param.type === 'select' && param.options) {
                  return (
                    <div key={param.key}>
                      <label className="block text-sm font-semibold text-gray-700 mb-1">
                        {param.label}
                      </label>
                      <select
                        value={rawVal}
                        onChange={(e) => handleParamChange(param.key, e.target.value)}
                        className="w-full px-3 py-2 border-2 border-gray-200 rounded-lg text-gray-800 focus:border-purple-500 focus:outline-none"
                      >
                        {param.options.map((opt) => (
                          <option key={opt} value={opt}>
                            {opt}
                          </option>
                        ))}
                      </select>
                    </div>
                  );
                }

                if (param.type === 'boolean') {
                  const checked = rawVal === 'true';
                  return (
                    <label
                      key={param.key}
                      className="flex items-center gap-2.5 text-sm font-semibold text-gray-700 cursor-pointer pt-1"
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={(e) =>
                          handleParamChange(param.key, e.target.checked ? 'true' : 'false')
                        }
                        className="w-4 h-4 accent-purple-600"
                      />
                      {param.label}
                    </label>
                  );
                }

                return (
                  <div key={param.key}>
                    <label className="block text-sm font-semibold text-gray-700 mb-1">
                      {param.label}
                      {param.required && <span className="text-red-500 ml-1">*</span>}
                    </label>
                    <input
                      type={param.type === 'number' ? 'number' : 'text'}
                      value={rawVal}
                      min={param.min}
                      max={param.max}
                      onChange={(e) => handleParamChange(param.key, e.target.value)}
                      className="w-full px-3 py-2 border-2 border-gray-200 rounded-lg text-gray-800 focus:border-purple-500 focus:outline-none"
                      placeholder={param.default !== undefined ? String(param.default) : ''}
                    />
                  </div>
                );
              })}

              {error && (
                <div className="flex items-center gap-2 p-3 bg-red-50 border border-red-200 rounded-lg">
                  <AlertCircle className="w-4 h-4 text-red-500 flex-shrink-0" />
                  <p className="text-xs text-red-700">{error}</p>
                </div>
              )}

              <button
                onClick={handleSubmit}
                disabled={submitting}
                className="w-full bg-gradient-to-r from-purple-600 to-blue-600 text-white py-3 rounded-lg font-semibold hover:from-purple-700 hover:to-blue-700 transition shadow-lg disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center"
              >
                {submitting ? (
                  <>
                    <Loader className="w-4 h-4 mr-2 animate-spin" />
                    Submitting...
                  </>
                ) : (
                  <>
                    <Upload className="w-4 h-4 mr-2" />
                    Submit Job
                  </>
                )}
              </button>
            </div>
          </div>

          {/* Active & Completed Jobs Panel */}
          <div className="bg-white rounded-2xl shadow-2xl p-6">
            <h2 className="text-xl font-bold text-gray-800 mb-5 flex items-center">
              <Activity className="w-5 h-5 mr-2 text-purple-600" />
              Jobs
            </h2>

            <div className="space-y-4 max-h-[650px] overflow-y-auto pr-1">
              {jobEntries.length === 0 ? (
                <div className="text-center py-12">
                  <Clock className="w-12 h-12 text-gray-300 mx-auto mb-3" />
                  <p className="text-gray-500">No jobs yet</p>
                  <p className="text-xs text-gray-400 mt-1">Submit a job to get started</p>
                </div>
              ) : (
                jobEntries.map(([jobId, job]) => {
                  const status = getDisplayStatus(job);
                  const total = job.total_tasks || 0;
                  const completed = job.completed_tasks || 0;
                  const pct = total > 0 ? Math.min(100, Math.round((completed / total) * 100)) : 0;

                  return (
                    <div
                      key={jobId}
                      className={`border-2 rounded-xl p-4 transition ${getStatusCardClass(status)}`}
                    >
                      <div className="flex items-start justify-between mb-2">
                        <div className="flex items-center gap-2.5">
                          {renderStatusIcon(status)}
                          <div>
                            <h3 className="font-bold text-gray-800 text-sm">{jobId}</h3>
                            <p className="text-xs text-gray-600 capitalize">
                              {job.job_type} &bull; {status}
                            </p>
                          </div>
                        </div>
                        {total > 0 && (
                          <span className="text-xs font-semibold text-gray-600">
                            {completed}/{total}
                          </span>
                        )}
                      </div>

                      {total > 0 && (
                        <div className="w-full bg-gray-200 rounded-full h-2 mb-3">
                          <div
                            className="bg-gradient-to-r from-purple-500 to-blue-500 h-2 rounded-full transition-all duration-300"
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                      )}

                      {job.error && (
                        <p className="text-xs text-red-700 bg-red-100 p-2 rounded mt-2">
                          {job.error}
                        </p>
                      )}

                      {/* Hashcat Result */}
                      {job.job_type === 'hashcat' && status === 'cracked' && (
                        <div className="mt-2 p-2.5 bg-green-100 border border-green-300 rounded-lg">
                          <p className="text-xs font-semibold text-green-800">
                            Password Cracked: {job.cracked_password || 'See download'}
                          </p>
                          {job.results?.map((key, idx) => (
                            <a
                              key={idx}
                              href={buildDownloadUrl(key)}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="text-xs text-blue-700 hover:underline flex items-center gap-1 mt-1"
                            >
                              <Download className="w-3.5 h-3.5" />
                              Download Result
                            </a>
                          ))}
                        </div>
                      )}

                      {/* Sort Result */}
                      {job.job_type === 'sort' && status === 'completed' && (
                        <div className="mt-2 p-2.5 bg-blue-100 border border-blue-300 rounded-lg">
                          <p className="text-xs font-semibold text-blue-800 mb-1">
                            Sort Complete
                          </p>
                          {job.results?.map((key, idx) => (
                            <a
                              key={idx}
                              href={buildDownloadUrl(key)}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="text-xs text-blue-700 hover:underline flex items-center gap-1"
                            >
                              <Download className="w-3.5 h-3.5" />
                              Download Sorted File
                            </a>
                          ))}
                        </div>
                      )}

                      {/* ML Training Leaderboard & Best Model */}
                      {job.job_type === 'ml_train' && (
                        <div className="mt-2 space-y-2">
                          {job.best_trial && (
                            <div className="p-2.5 bg-emerald-100 border border-emerald-300 rounded-lg">
                              <div className="flex items-center gap-1.5 text-xs font-bold text-emerald-900">
                                <Award className="w-4 h-4" />
                                Best {job.best_trial.metric_name}: {job.best_trial.score} (Trial #
                                {job.best_trial.trial_id})
                              </div>
                              <p className="text-[11px] text-emerald-800 mt-1 font-mono break-all">
                                {JSON.stringify(job.best_trial.hyperparams)}
                              </p>
                            </div>
                          )}

                          {job.trials && job.trials.length > 0 && (
                            <div className="bg-white/80 rounded border border-gray-200 p-2 max-h-32 overflow-y-auto">
                              <p className="text-[11px] font-semibold text-gray-600 mb-1">
                                Trial Leaderboard
                              </p>
                              {job.trials.map((t) => (
                                <div
                                  key={t.trial_id}
                                  className="flex justify-between text-[11px] text-gray-700 py-0.5 border-b last:border-b-0 border-gray-100"
                                >
                                  <span>
                                    #{t.trial_id} ({String(t.hyperparams.estimator || 'model')})
                                  </span>
                                  <span className="font-semibold">
                                    {t.score} ({t.elapsed_sec ?? '-'}s)
                                  </span>
                                </div>
                              ))}
                            </div>
                          )}

                          {status === 'completed' &&
                            job.results?.map((key, idx) => (
                              <a
                                key={idx}
                                href={buildDownloadUrl(key)}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="text-xs text-blue-700 hover:underline flex items-center gap-1"
                              >
                                <Download className="w-3.5 h-3.5" />
                                Download {key.split('/').pop()}
                              </a>
                            ))}
                        </div>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          </div>

          {/* Cluster Workers Panel */}
          <div className="bg-white rounded-2xl shadow-2xl p-6">
            <h2 className="text-xl font-bold text-gray-800 mb-5 flex items-center">
              <Server className="w-5 h-5 mr-2 text-purple-600" />
              Cluster Workers
            </h2>

            <div className="space-y-3 max-h-[650px] overflow-y-auto pr-1">
              {workerList.length === 0 ? (
                <div className="text-center py-12">
                  <Cpu className="w-12 h-12 text-gray-300 mx-auto mb-3" />
                  <p className="text-gray-500">No workers registered</p>
                  <p className="text-xs text-gray-400 mt-1">
                    Start a worker container to join the cluster
                  </p>
                </div>
              ) : (
                workerList.map((worker) => {
                  const statusColor =
                    worker.status === 'busy'
                      ? 'bg-blue-100 text-blue-800'
                      : worker.status === 'online'
                      ? 'bg-green-100 text-green-800'
                      : 'bg-gray-200 text-gray-600';

                  return (
                    <div
                      key={worker.worker_id}
                      className="border border-gray-200 rounded-xl p-4 bg-gray-50"
                    >
                      <div className="flex items-center justify-between mb-2">
                        <div>
                          <p className="font-bold text-gray-800 text-sm">{worker.name}</p>
                          <p className="text-[11px] text-gray-500 font-mono">
                            {worker.worker_id.slice(0, 8)}
                          </p>
                        </div>
                        <span
                          className={`px-2.5 py-0.5 rounded-full text-xs font-semibold capitalize ${statusColor}`}
                        >
                          {worker.status}
                        </span>
                      </div>

                      <div className="grid grid-cols-3 gap-2 text-xs text-gray-700 mt-2">
                        <div className="bg-white p-2 rounded border border-gray-200 text-center">
                          <span className="block text-[10px] text-gray-400">CPUs</span>
                          <span className="font-semibold">{worker.capabilities.cpus}</span>
                        </div>
                        <div className="bg-white p-2 rounded border border-gray-200 text-center">
                          <span className="block text-[10px] text-gray-400">RAM</span>
                          <span className="font-semibold">{worker.capabilities.ram_gb} GB</span>
                        </div>
                        <div className="bg-white p-2 rounded border border-gray-200 text-center">
                          <span className="block text-[10px] text-gray-400">GPUs</span>
                          <span className="font-semibold">{worker.capabilities.gpus}</span>
                        </div>
                      </div>

                      <div className="mt-2 flex items-center justify-between text-[11px] text-gray-500">
                        <span>
                          {worker.active_task_id
                            ? `Task: ${worker.active_task_id.slice(0, 8)}`
                            : 'Idle'}
                        </span>
                        <span>Heartbeat: {formatHeartbeatAge(worker.last_heartbeat)}</span>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default CrowdComputeApp;
