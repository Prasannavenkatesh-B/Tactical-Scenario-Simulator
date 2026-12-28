import React from 'react';
import { ChevronDown, ChevronUp, Maximize2, Minimize2 } from 'lucide-react';
import type { ThemeMode } from '../types/tactical';

interface CollapsibleCardProps {
  title: string;
  badge?: string;
  expanded: boolean;
  maximized: boolean;
  onToggleExpand: () => void;
  onToggleMaximize: () => void;
  theme: ThemeMode;
  children: React.ReactNode;
}

export const CollapsibleCard: React.FC<CollapsibleCardProps> = ({
  title,
  badge,
  expanded,
  maximized,
  onToggleExpand,
  onToggleMaximize,
  theme,
  children,
}) => {
  const isLight = theme === 'light';

  return (
    <section
      className={`rounded-xl border transition-all duration-200 overflow-hidden ${
        maximized ? 'flex-1 flex flex-col min-h-0' : 'shrink-0'
      } ${
        isLight
          ? 'bg-white border-slate-200 shadow-sm'
          : 'bg-slate-900/80 border-slate-800'
      }`}
    >
      {/* Compact Dynamic Header Bar */}
      <div
        className={`flex items-center justify-between px-3 py-1.5 select-none ${
          expanded ? 'border-b border-slate-200 dark:border-slate-800' : ''
        } ${isLight ? 'bg-slate-50/80' : 'bg-slate-950/60'}`}
      >
        <button
          type="button"
          onClick={onToggleExpand}
          className="flex items-center space-x-1.5 text-left flex-1 min-w-0 group"
          title={expanded ? `Minimize ${title}` : `Expand ${title}`}
        >
          {expanded ? (
            <ChevronDown className="w-3.5 h-3.5 text-sky-500 shrink-0" />
          ) : (
            <ChevronUp className="w-3.5 h-3.5 text-slate-400 shrink-0 rotate-180" />
          )}
          <span className="text-[10px] font-black uppercase tracking-wider text-slate-500 dark:text-slate-300 group-hover:text-sky-500 truncate">
            {title}
          </span>
          {badge && !expanded && (
            <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-500 truncate">
              {badge}
            </span>
          )}
        </button>

        <div className="flex items-center space-x-1 shrink-0 ml-2">
          <button
            type="button"
            onClick={onToggleMaximize}
            className={`p-1 rounded transition ${
              maximized
                ? 'bg-sky-500/20 text-sky-500'
                : 'text-slate-400 hover:text-sky-500 hover:bg-slate-200/70 dark:hover:bg-slate-800'
            }`}
            title={maximized ? `Restore ${title}` : `Maximize ${title}`}
          >
            {maximized ? <Minimize2 className="w-3 h-3" /> : <Maximize2 className="w-3 h-3" />}
          </button>
        </div>
      </div>

      {/* Collapsible Body */}
      {expanded && (
        <div className={`${maximized ? 'flex-1 overflow-y-auto' : ''}`}>
          {children}
        </div>
      )}
    </section>
  );
};
