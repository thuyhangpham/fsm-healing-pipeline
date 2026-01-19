#!/usr/bin/env python3
"""
Generate Visualizations for Research Paper

This script generates all visualizations needed for the Results section:
1. MTTR Trend Chart
2. System State Transitions (FSM)
3. Healing Event Timeline
4. Article Collection Rate
5. Sentiment Distribution (if available)

Usage:
    python scripts/generate_visualizations.py
"""

import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
from collections import Counter

# Add project root to sys.path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import seaborn as sns
    import numpy as np
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    print("Warning: matplotlib/seaborn not available. Install with: pip install matplotlib seaborn numpy")
    sys.exit(1)

from scripts.metrics_monitor import MetricsMonitor


class VisualizationGenerator:
    """Generate visualizations for research paper"""
    
    def __init__(self):
        self.project_root = project_root
        self.reports_dir = self.project_root / "data" / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.opinions_dir = self.project_root / "data" / "production" / "opinions"
        
        # Set style
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
        # Initialize metrics monitor
        self.monitor = MetricsMonitor()
    
    def generate_mttr_trend_chart(self) -> Optional[Path]:
        """Generate MTTR trend chart over time"""
        try:
            print("[Chart] Generating MTTR Trend Chart...")
            
            stats = self.monitor.get_stats()
            heal_events = stats.get('heal_events', [])
            
            if not heal_events:
                print("   [Skip] No healing events found, skipping MTTR chart")
                return None
            
            # Extract timestamps and durations
            timestamps = []
            durations = []
            
            for event in heal_events:
                try:
                    ts_str = event.get('timestamp', '')
                    if ts_str:
                        ts = datetime.fromisoformat(ts_str)
                        timestamps.append(ts)
                        durations.append(event.get('duration_to_fix', 0))
                except Exception as e:
                    continue
            
            if not timestamps:
                print("   [Skip] No valid timestamps found, skipping MTTR chart")
                return None
            
            # Create figure
            fig, ax = plt.subplots(figsize=(12, 6))
            
            # Plot MTTR over time
            ax.plot(timestamps, durations, marker='o', linewidth=2, markersize=8, 
                   label='MTTR per Event', color='#2E86AB')
            
            # Add average line
            avg_mttr = sum(durations) / len(durations)
            ax.axhline(y=avg_mttr, color='r', linestyle='--', linewidth=2, 
                      label=f'Average MTTR: {avg_mttr:.1f}s', alpha=0.7)
            
            # Add target line
            target_mttr = 60
            ax.axhline(y=target_mttr, color='g', linestyle='--', linewidth=2, 
                      label=f'Target: {target_mttr}s', alpha=0.7)
            
            # Formatting
            ax.set_xlabel('Time', fontsize=12, fontweight='bold')
            ax.set_ylabel('MTTR (seconds)', fontsize=12, fontweight='bold')
            ax.set_title('Mean Time To Recovery (MTTR) Trend', fontsize=14, fontweight='bold')
            ax.legend(loc='best', fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # Format x-axis dates
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
            plt.xticks(rotation=45)
            
            plt.tight_layout()
            
            # Save figure
            output_file = self.reports_dir / "mttr_trend.png"
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"   [OK] Saved: {output_file}")
            return output_file
            
        except Exception as e:
            print(f"   [ERROR] Error generating MTTR chart: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def generate_healing_timeline(self) -> Optional[Path]:
        """Generate healing event timeline"""
        try:
            print("[Chart] Generating Healing Event Timeline...")
            
            stats = self.monitor.get_stats()
            heal_events = stats.get('heal_events', [])
            crashes = stats.get('crashes', [])
            
            if not heal_events and not crashes:
                print("   [Skip] No events found, skipping timeline")
                return None
            
            # Create figure
            fig, ax = plt.subplots(figsize=(14, 6))
            
            # Plot healing events
            heal_times = []
            heal_durations = []
            for event in heal_events:
                try:
                    ts = datetime.fromisoformat(event.get('timestamp', ''))
                    heal_times.append(ts)
                    heal_durations.append(event.get('duration_to_fix', 0))
                except:
                    continue
            
            if heal_times:
                # Create horizontal bars for healing events
                for i, (ts, duration) in enumerate(zip(heal_times, heal_durations)):
                    ax.barh(i, duration, left=0, height=0.6, color='#06A77D', 
                           alpha=0.7, label='Healing Event' if i == 0 else '')
                    ax.text(duration + 1, i, f'{duration:.1f}s', 
                           va='center', fontsize=9)
            
            # Plot crash events
            crash_times = []
            for crash in crashes:
                try:
                    ts = datetime.fromisoformat(crash.get('timestamp', ''))
                    crash_times.append(ts)
                except:
                    continue
            
            if crash_times:
                for i, ts in enumerate(crash_times):
                    ax.scatter(0, len(heal_times) + i, color='red', s=200, 
                             marker='X', label='Crash Event' if i == 0 else '', zorder=5)
            
            # Formatting
            ax.set_xlabel('Duration (seconds)', fontsize=12, fontweight='bold')
            ax.set_ylabel('Event Index', fontsize=12, fontweight='bold')
            ax.set_title('Healing Event Timeline', fontsize=14, fontweight='bold')
            ax.legend(loc='best', fontsize=10)
            ax.grid(True, alpha=0.3, axis='x')
            
            plt.tight_layout()
            
            # Save figure
            output_file = self.reports_dir / "healing_timeline.png"
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"   [OK] Saved: {output_file}")
            return output_file
            
        except Exception as e:
            print(f"   [ERROR] Error generating timeline: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def generate_system_metrics_summary(self) -> Optional[Path]:
        """Generate system metrics summary chart"""
        try:
            print("[Chart] Generating System Metrics Summary...")
            
            metrics = self.monitor.calculate_metrics()
            
            # Create figure with subplots
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            # 1. Uptime and Success Rate (Pie Chart)
            ax1 = axes[0, 0]
            successful = metrics['successful_cycles']
            failed = metrics['total_cycles'] - successful
            ax1.pie([successful, failed], labels=['Successful', 'Failed'], 
                   autopct='%1.1f%%', startangle=90, colors=['#06A77D', '#D00000'])
            ax1.set_title('System Uptime', fontsize=12, fontweight='bold')
            
            # 2. MTTR Distribution (Bar Chart)
            ax2 = axes[0, 1]
            stats = self.monitor.get_stats()
            heal_events = stats.get('heal_events', [])
            durations = [e.get('duration_to_fix', 0) for e in heal_events]
            
            if durations:
                ax2.bar(range(len(durations)), durations, color='#2E86AB', alpha=0.7)
                ax2.axhline(y=60, color='r', linestyle='--', label='Target: 60s', alpha=0.7)
                ax2.set_xlabel('Healing Event', fontsize=10)
                ax2.set_ylabel('MTTR (seconds)', fontsize=10)
                ax2.set_title('MTTR Distribution', fontsize=12, fontweight='bold')
                ax2.legend()
                ax2.grid(True, alpha=0.3, axis='y')
            else:
                ax2.text(0.5, 0.5, 'No healing events', ha='center', va='center', 
                        transform=ax2.transAxes)
                ax2.set_title('MTTR Distribution', fontsize=12, fontweight='bold')
            
            # 3. Recovery Rate (Bar Chart)
            ax3 = axes[1, 0]
            crashes = metrics['total_crashes']
            heals = metrics['total_heals']
            recovery_rate = metrics['recovery_rate_percent']
            
            categories = ['Crashes', 'Heals', 'Recovery Rate']
            values = [crashes, heals, recovery_rate]
            colors = ['#D00000', '#06A77D', '#FFB627']
            
            bars = ax3.bar(categories, values, color=colors, alpha=0.7)
            ax3.set_ylabel('Count / Percentage', fontsize=10)
            ax3.set_title('Recovery Metrics', fontsize=12, fontweight='bold')
            ax3.grid(True, alpha=0.3, axis='y')
            
            # Add value labels on bars
            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height,
                        f'{val:.1f}' if val < 100 else f'{int(val)}',
                        ha='center', va='bottom', fontsize=9)
            
            # 4. Article Collection (Bar Chart)
            ax4 = axes[1, 1]
            total_articles = metrics['total_articles']
            total_cycles = metrics['total_cycles']
            avg_per_cycle = total_articles / total_cycles if total_cycles > 0 else 0
            
            ax4.bar(['Total Articles', 'Avg per Cycle'], 
                   [total_articles, avg_per_cycle], 
                   color=['#2E86AB', '#FFB627'], alpha=0.7)
            ax4.set_ylabel('Count', fontsize=10)
            ax4.set_title('Data Collection', fontsize=12, fontweight='bold')
            ax4.grid(True, alpha=0.3, axis='y')
            
            # Add value labels
            for i, val in enumerate([total_articles, avg_per_cycle]):
                ax4.text(i, val, f'{val:.1f}', ha='center', va='bottom', fontsize=9)
            
            plt.suptitle('System Reliability Metrics Summary', fontsize=16, fontweight='bold', y=0.995)
            plt.tight_layout()
            
            # Save figure
            output_file = self.reports_dir / "system_metrics_summary.png"
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"   [OK] Saved: {output_file}")
            return output_file
            
        except Exception as e:
            print(f"   [ERROR] Error generating metrics summary: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def generate_sentiment_distribution(self) -> Optional[Path]:
        """Generate sentiment distribution chart (if sentiment data available)"""
        try:
            print("[Chart] Generating Sentiment Distribution Chart...")
            
            # Check if sentiment summary exists (prefer PhoBERT-only version)
            sentiment_summary_file = self.reports_dir / "sentiment_summary_phobert_only.json"
            if not sentiment_summary_file.exists():
                sentiment_summary_file = self.reports_dir / "sentiment_summary.json"
            if not sentiment_summary_file.exists():
                print("   [Skip] Sentiment summary not found, skipping sentiment chart")
                print("      Run: python scripts/run_sentiment_analysis.py first")
                return None
            
            # Load sentiment summary
            with open(sentiment_summary_file, 'r', encoding='utf-8') as f:
                summary = json.load(f)
            
            sentiment_dist = summary.get('sentiment_distribution', {})
            counts = sentiment_dist.get('counts', {})
            
            if not counts:
                print("   [Skip] No sentiment data found, skipping chart")
                return None
            
            # Create figure
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
            
            # 1. Bar chart
            labels = ['Positive', 'Neutral', 'Negative']
            values = [counts.get(label, 0) for label in labels]
            colors = ['#06A77D', '#FFB627', '#D00000']
            
            bars = ax1.bar(labels, values, color=colors, alpha=0.7)
            ax1.set_ylabel('Number of Articles', fontsize=12, fontweight='bold')
            ax1.set_title('Sentiment Distribution (Count)', fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3, axis='y')
            
            # Add value labels
            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{val}', ha='center', va='bottom', fontsize=10, fontweight='bold')
            
            # 2. Pie chart
            percentages = sentiment_dist.get('percentages', {})
            pie_values = [percentages.get(label, 0) for label in labels]
            
            ax2.pie(values, labels=labels, autopct='%1.1f%%', startangle=90, 
                   colors=colors, textprops={'fontsize': 10, 'fontweight': 'bold'})
            ax2.set_title('Sentiment Distribution (Percentage)', fontsize=12, fontweight='bold')
            
            plt.suptitle('Sentiment Analysis Results (Post-Processing)', 
                        fontsize=14, fontweight='bold', y=1.0)
            plt.tight_layout()
            
            # Save figure
            output_file = self.reports_dir / "sentiment_distribution.png"
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"   [OK] Saved: {output_file}")
            return output_file
            
        except Exception as e:
            print(f"   [ERROR] Error generating sentiment chart: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def generate_all(self) -> Dict[str, Optional[Path]]:
        """Generate all visualizations"""
        print("="*80)
        print("GENERATING RESEARCH PAPER VISUALIZATIONS")
        print("="*80)
        print()
        
        results = {}
        
        # Generate all charts
        results['mttr_trend'] = self.generate_mttr_trend_chart()
        results['healing_timeline'] = self.generate_healing_timeline()
        results['system_metrics'] = self.generate_system_metrics_summary()
        results['sentiment_distribution'] = self.generate_sentiment_distribution()
        
        # Summary
        print("\n" + "="*80)
        print("VISUALIZATION GENERATION COMPLETE")
        print("="*80)
        
        generated = [k for k, v in results.items() if v is not None]
        skipped = [k for k, v in results.items() if v is None]
        
        print(f"\n[OK] Generated: {len(generated)} visualizations")
        for name in generated:
            print(f"   - {name}")
        
        if skipped:
            print(f"\n[Skip] Skipped: {len(skipped)} visualizations")
            for name in skipped:
                print(f"   - {name}")
        
        print(f"\nAll visualizations saved to: {self.reports_dir}")
        
        return results


def main():
    """Main entry point"""
    generator = VisualizationGenerator()
    generator.generate_all()


if __name__ == "__main__":
    main()

