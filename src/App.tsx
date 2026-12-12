import { useRef, useState } from 'react';
import {
  Activity,
  Brain,
  ExternalLink,
  Gamepad2,
  Grid3x3,
  Mountain,
  Network,
  Sparkles,
  Volume2,
  VolumeX,
} from 'lucide-react';
import {
  DEFAULT_CREATOR_CONFIG,
  type CreatorStudioConfig,
  type LabId,
} from './types/lab';
import { sfx } from './audio/sfx';
import { BackpropLab } from './components/BackpropLab';
import { LandscapeLab } from './components/LandscapeLab';
import { AttentionLab } from './components/AttentionLab';
import { ConvolutionLab } from './components/ConvolutionLab';
import { DiffusionLab } from './components/DiffusionLab';
import { QLearningLab } from './components/QLearningLab';
import { CreatorBar } from './components/CreatorBar';

const LAB_TABS: Array<{
  id: LabId;
  label: string;
  shortLabel: string;
  icon: typeof Brain;
}> = [
  { id: 'backprop', label: 'Backprop Arena', shortLabel: 'Backprop', icon: Activity },
  { id: 'landscape', label: '3D Loss Race', shortLabel: '3D Race', icon: Mountain },
  { id: 'attention', label: 'Transformer Attention', shortLabel: 'Attention', icon: Network },
  { id: 'convolution', label: 'Convolution Kernels', shortLabel: 'Conv', icon: Grid3x3 },
  { id: 'diffusion', label: 'Diffusion & Flow', shortLabel: 'Diffusion', icon: Sparkles },
  { id: 'qlearning', label: 'Q-Learning Arena', shortLabel: 'Q-Learn', icon: Gamepad2 },
];

export function App() {
  const [activeLab, setActiveLab] = useState<LabId>('backprop');
  const [creatorConfig, setCreatorConfig] = useState<CreatorStudioConfig>(() => ({
    ...DEFAULT_CREATOR_CONFIG,
  }));
  const [soundEnabled, setSoundEnabled] = useState<boolean>(() => sfx.isEnabled());
  const [isRecording, setIsRecording] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const handleLabSwitch = (id: LabId) => {
    if (isRecording || id === activeLab) return;
    sfx.playTabSwitch();
    setActiveLab(id);
  };

  const handleToggleSound = () => {
    const next = sfx.toggle();
    setSoundEnabled(next);
  };

  return (
    <div
      data-testid="neurallab-app"
      className="min-h-screen w-full overflow-x-hidden lab-backdrop text-slate-100 flex flex-col"
    >
      {/* Sticky Top Header */}
      <header className="sticky top-0 z-30 w-full backdrop-blur-md bg-[#060913]/85 border-b border-slate-800/80">
        <div className="max-w-7xl mx-auto px-3 sm:px-5 py-2.5 flex flex-wrap items-center justify-between gap-2.5">
          {/* Brand */}
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-cyan-400/25 via-violet-500/25 to-rose-500/25 border border-cyan-400/40 flex items-center justify-center shadow-[0_0_18px_rgba(34,211,238,0.2)] shrink-0">
              <Brain className="w-4 h-4 text-cyan-300" />
            </div>
            <div className="min-w-0 leading-tight">
              <h1 className="text-sm sm:text-base font-bold tracking-tight text-white truncate">
                NeuralLab Studio
              </h1>
              <p className="text-[10px] font-mono text-slate-400 truncate">
                60fps Deep Learning Visualizer
              </p>
            </div>
          </div>

          {/* 6 Lab Switcher Tabs: 3×2 grid on phones, 6×1 on tablets, inline pill row on desktop */}
          <nav
            aria-label="Interactive AI Laboratories"
            className="order-3 lg:order-2 w-full lg:w-auto grid grid-cols-3 sm:grid-cols-6 lg:flex lg:items-center gap-1 rounded-xl bg-slate-950/85 p-1 border border-slate-800/90"
          >
            {LAB_TABS.map((tab) => {
              const Icon = tab.icon;
              const active = activeLab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  data-testid={`lab-tab-${tab.id}`}
                  aria-pressed={active}
                  disabled={isRecording}
                  title={isRecording ? 'Stop recording before switching labs' : tab.label}
                  aria-label={tab.label}
                  onClick={() => handleLabSwitch(tab.id)}
                  className={`min-w-0 inline-flex items-center justify-center gap-1.5 rounded-lg px-1.5 sm:px-2.5 py-1.5 text-xs font-semibold transition border ${
                    active
                      ? 'bg-cyan-500/20 text-cyan-100 border-cyan-400/50 shadow-[0_0_16px_rgba(34,211,238,0.16)]'
                      : 'text-slate-400 border-transparent hover:text-slate-200 hover:bg-slate-800/60'
                  } disabled:opacity-45 disabled:cursor-not-allowed`}
                >
                  <Icon className="w-3.5 h-3.5 shrink-0" />
                  <span className="truncate whitespace-nowrap">{tab.shortLabel}</span>
                </button>
              );
            })}
          </nav>

          {/* Right Controls: Sound Toggle + External Ecosystem Links */}
          <div className="order-2 lg:order-3 min-w-0 max-w-full flex flex-wrap items-center gap-1.5 sm:gap-2">
            <button
              type="button"
              data-testid="btn-sound-toggle"
              aria-pressed={soundEnabled}
              aria-label={soundEnabled ? 'Mute sound effects' : 'Enable sound effects'}
              onClick={handleToggleSound}
              className={`inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-xs font-medium border transition ${
                soundEnabled
                  ? 'bg-cyan-500/18 text-cyan-200 border-cyan-400/45'
                  : 'bg-slate-900/80 text-slate-400 border-slate-700/80 hover:text-slate-200'
              }`}
            >
              {soundEnabled ? (
                <Volume2 className="w-3.5 h-3.5 text-cyan-300 shrink-0" />
              ) : (
                <VolumeX className="w-3.5 h-3.5 shrink-0" />
              )}
              <span className="hidden sm:inline">{soundEnabled ? 'SFX On' : 'Muted'}</span>
            </button>

            <a
              href="https://xayn0.github.io/evobot-studio/"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 rounded-xl px-2 py-1.5 text-[11px] font-medium bg-slate-900/75 text-slate-300 border border-slate-800 hover:border-cyan-400/50 hover:text-cyan-200 transition whitespace-nowrap"
            >
              <span>EvoBot Studio ↗</span>
              <ExternalLink className="w-2.5 h-2.5 opacity-60 hidden sm:inline" />
            </a>

            <a
              href="https://xayn0.github.io/pocketplay-os/"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 rounded-xl px-2 py-1.5 text-[11px] font-medium bg-slate-900/75 text-slate-300 border border-slate-800 hover:border-violet-400/50 hover:text-violet-200 transition whitespace-nowrap"
            >
              <span>PocketPlay OS ↗</span>
              <ExternalLink className="w-2.5 h-2.5 opacity-60 hidden sm:inline" />
            </a>

            <a
              href="https://xayn0.github.io/mujoco-rl-3d/"
              target="_blank"
              rel="noopener noreferrer"
              data-testid="link-mujoco-3d"
              className="inline-flex items-center gap-1 rounded-xl px-2 py-1.5 text-[11px] font-medium bg-slate-900/75 text-slate-300 border border-slate-800 hover:border-emerald-400/50 hover:text-emerald-200 transition whitespace-nowrap"
            >
              <span>MuJoCo 3D ↗</span>
              <ExternalLink className="w-2.5 h-2.5 opacity-60 hidden sm:inline" />
            </a>
          </div>
        </div>
      </header>

      {/* Main Lab Stage */}
      <main className="flex-1 w-full max-w-7xl mx-auto px-3 sm:px-5 py-4 flex flex-col justify-between">
        <div className="min-w-0">
          {activeLab === 'backprop' && (
            <BackpropLab canvasRef={canvasRef} creatorConfig={creatorConfig} />
          )}
          {activeLab === 'landscape' && (
            <LandscapeLab canvasRef={canvasRef} creatorConfig={creatorConfig} />
          )}
          {activeLab === 'attention' && (
            <AttentionLab canvasRef={canvasRef} creatorConfig={creatorConfig} />
          )}
          {activeLab === 'convolution' && (
            <ConvolutionLab canvasRef={canvasRef} creatorConfig={creatorConfig} />
          )}
          {activeLab === 'diffusion' && (
            <DiffusionLab canvasRef={canvasRef} creatorConfig={creatorConfig} />
          )}
          {activeLab === 'qlearning' && (
            <QLearningLab canvasRef={canvasRef} creatorConfig={creatorConfig} />
          )}
        </div>

        <CreatorBar
          creatorConfig={creatorConfig}
          onChange={setCreatorConfig}
          activeLab={activeLab}
          canvasRef={canvasRef}
          isRecording={isRecording}
          onRecordingChange={setIsRecording}
        />
      </main>
    </div>
  );
}

export default App;
