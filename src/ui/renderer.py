"""Top-level visual compositor managing layer Z-ordering, HUD, and frame diagnostics."""

import pygame

from src.ui.config import (
    ACCENT_COLOR,
    BG_COLOR,
    BORDER_COLOR,
    HIGHLIGHT_COLOR,
    MENU_HEIGHT,
    SIDEBAR_HEIGHT,
    SIDEBAR_OFFSET_X,
    SIDEBAR_OFFSET_Y,
    SIDEBAR_WIDTH,
    TEXT_COLOR,
    TEXT_MUTED_COLOR,
    TIMELINE_HEIGHT,
    TIMELINE_OFFSET_X,
    TIMELINE_OFFSET_Y,
    WINDOW_WIDTH,
)
from src.ui.entity_sprites import EntitySpriteRenderer
from src.ui.map_view import MapView
from src.ui.overlays import OverlayRenderer
from src.ui.sidebar import Sidebar
from src.ui.state import UIState
from src.ui.timeline import Timeline


class Renderer:
    """Top-level compositor: integrates map viewport, entity sprites, overlays, sidebar, and transport timeline."""

    def __init__(self, screen: pygame.Surface, state: UIState) -> None:
        self.screen = screen
        self.state = state

        # Subsystems
        self.map_view = MapView(screen, state)
        self.entity_sprites = EntitySpriteRenderer(screen, state, self.map_view)
        self.overlays = OverlayRenderer(screen, state, self.map_view)

        sidebar_rect = pygame.Rect(SIDEBAR_OFFSET_X, SIDEBAR_OFFSET_Y, SIDEBAR_WIDTH, SIDEBAR_HEIGHT)
        self.sidebar = Sidebar(screen, state, sidebar_rect)
        self.sidebar.map_view = self.map_view  # type: ignore[attr-defined]

        timeline_rect = pygame.Rect(TIMELINE_OFFSET_X, TIMELINE_OFFSET_Y, WINDOW_WIDTH, TIMELINE_HEIGHT)
        self.timeline = Timeline(screen, state, timeline_rect)

        self.menu_font = pygame.font.SysFont("sans-serif", 11)
        self.title_font = pygame.font.SysFont("sans-serif", 12, bold=True)
        self.fps_font = pygame.font.SysFont("monospace", 10, bold=True)
        self.last_fps: float = 60.0
        self.active_menu: str | None = None
        self.menu_rects: dict[str, pygame.Rect] = {}
        self.dropdown_regions: list[tuple[pygame.Rect, str]] = []
        self.show_help_modal: bool = False

    def render(self) -> None:
        """Execute full frame composite across all visual layers in strict Z-order."""
        # 1. Background Fill
        self.screen.fill(BG_COLOR)

        # 2. Map (Terrain elevation, operational zones, grid, border)
        self.map_view.render()

        # 3. Trajectory flight trails (under vehicles)
        if self.state.show_trajectories:
            self.overlays.render_trajectories()

        # 4. Sensor footprints (under WEZ)
        if self.state.show_sensor:
            for entity in self.state.entities.values():
                if entity.is_alive():
                    self.overlays.render_sensor_range(entity)

        # 5. Weapon Engagement Zone (WEZ) arcs
        if self.state.show_wez:
            for entity in self.state.entities.values():
                if entity.is_alive():
                    self.overlays.render_wez(entity)

        # 6. Entity sprites, selections, and explosion bursts
        self.entity_sprites.render_all()

        # 7. Entity tactical labels
        if self.state.show_labels:
            self.overlays.render_labels()

        # 8. Boundary proximity alert
        self.overlays.render_boundary_warning()

        # 8b. Mission Complete / AAR Debrief Overlay (replaces silent pause)
        if getattr(self.state, "aar_summary", None) is not None:
            self._render_aar_overlay(self.state.aar_summary)  # type: ignore[arg-type]

        # 9. Sidebar control panel & palette
        self.sidebar.render()

        # 10. Timeline playback bar
        self.timeline.render()

        # 11. Application Menubar
        self._render_menubar()

        # 12. Frame diagnostics / FPS indicator
        self.render_fps()

    def _render_menubar(self) -> None:
        """Render top menu strip with branding and system status."""
        menu_rect = pygame.Rect(0, 0, WINDOW_WIDTH, MENU_HEIGHT)
        pygame.draw.rect(self.screen, (22, 22, 30), menu_rect)
        pygame.draw.line(self.screen, BORDER_COLOR, menu_rect.bottomleft, menu_rect.bottomright, 1)

        # Branding
        title_surf = self.title_font.render("TSS  TACTICAL SIMULATION SYSTEM  [DRDO]", True, ACCENT_COLOR)
        self.screen.blit(title_surf, (14, 7))

        ai_surf = self.menu_font.render("[AI: H-MARL 6,000 ITERS | 100% WIN RATE]", True, (80, 255, 140))
        self.screen.blit(ai_surf, (330, 8))

        # Menu options
        items = ["File", "Scenario", "View", "Help"]
        cur_x = 640
        self.menu_rects.clear()
        for item in items:
            t_surf = self.menu_font.render(item, True, HIGHLIGHT_COLOR if self.active_menu == item else TEXT_COLOR)
            hit_rect = pygame.Rect(cur_x - 6, 2, t_surf.get_width() + 12, MENU_HEIGHT - 4)
            if self.active_menu == item:
                pygame.draw.rect(self.screen, (40, 52, 70), hit_rect, border_radius=3)
            self.screen.blit(t_surf, (cur_x, 8))
            self.menu_rects[item] = hit_rect
            cur_x += t_surf.get_width() + 24

        # Mode hint
        if self.state.mode == "edit":
            hint = self.menu_font.render("EDIT MODE: Click map to place unit | ESC to cancel", True, HIGHLIGHT_COLOR)
            self.screen.blit(hint, (WINDOW_WIDTH - 520, 8))

        # Active dropdown menu
        self._render_active_dropdown()
        if self.show_help_modal:
            self._render_help_overlay()

    def _get_menu_entries(self, name: str) -> list[tuple[str, str]]:
        if name == "File":
            return [("New Scenario (Ctrl+N)", "file_new"), ("Save Scenario (Ctrl+S)", "file_save"), ("Load Last (Ctrl+O)", "file_load")]
        if name == "Scenario":
            return [(f"Load Level {i}", f"lvl_{i}") for i in range(1, 6)] + [("Clear Borders/NFZ", "clear_zones")]
        if name == "View":
            return [
                ("Toggle Grid (G)", "view_grid"),
                ("Toggle WEZ (W)", "view_wez"),
                ("Toggle Sensors (S)", "view_sensor"),
                ("Toggle Trails (T)", "view_trails"),
                ("Toggle Labels (L)", "view_labels"),
            ]
        return [("Keyboard Shortcuts", "help_toggle")]

    def _render_active_dropdown(self) -> None:
        self.dropdown_regions.clear()
        if not self.active_menu or self.active_menu not in self.menu_rects:
            return
        anchor = self.menu_rects[self.active_menu]
        entries = self._get_menu_entries(self.active_menu)
        item_h = 24
        menu_w = 178
        box = pygame.Rect(anchor.left, MENU_HEIGHT, menu_w, len(entries) * item_h + 6)
        pygame.draw.rect(self.screen, (24, 30, 42), box, border_radius=4)
        pygame.draw.rect(self.screen, BORDER_COLOR, box, 1, border_radius=4)
        for idx, (label, act) in enumerate(entries):
            row = pygame.Rect(box.left + 3, box.top + 3 + idx * item_h, menu_w - 6, item_h)
            surf = self.menu_font.render(label, True, TEXT_COLOR)
            self.screen.blit(surf, (row.left + 8, row.top + 5))
            self.dropdown_regions.append((row, act))

    def _render_help_overlay(self) -> None:
        card = pygame.Rect(WINDOW_WIDTH // 2 - 210, 120, 420, 200)
        pygame.draw.rect(self.screen, (16, 22, 34), card, border_radius=8)
        pygame.draw.rect(self.screen, ACCENT_COLOR, card, 2, border_radius=8)
        title = self.title_font.render("TSS KEYBOARD SHORTCUTS (click Help to close)", True, ACCENT_COLOR)
        self.screen.blit(title, title.get_rect(center=(card.centerx, card.top + 24)))
        rows = [
            "Space : Play / Pause Simulation",
            "G / W / S / T / L : Grid / WEZ / Sensors / Trails / Labels",
            "1-9 / Tab : Select or Cycle Manual Control",
            "Arrows / F / R : Steer / Cannon / Rocket (Manual Mode)",
            "Ctrl+N / Ctrl+S / Ctrl+O : New / Save / Load Scenario",
            "Border / NFZ Tool : Drag rectangle on map to draw zone",
        ]
        for idx, txt in enumerate(rows):
            s = self.menu_font.render(txt, True, TEXT_COLOR)
            self.screen.blit(s, (card.left + 20, card.top + 54 + idx * 22))

    def handle_menubar_click(self, x: int, y: int) -> bool:
        """Handle clicks on the top menubar and open dropdown entries."""
        from src.simulator.scenarios import generate_scenario

        # Check open dropdown items first
        for row, act in self.dropdown_regions:
            if row.collidepoint(x, y):
                if act == "file_new":
                    self.state.mode = "edit"
                    self.state.scenario_config.blue_entities.clear()
                    self.state.scenario_config.red_entities.clear()
                    self.state.reset_simulation()
                elif act == "file_save":
                    self.state.save_scenario("User_Tactical_Scenario")
                elif act == "file_load":
                    scenarios = self.state.scenario_io.list_scenarios()
                    if scenarios:
                        self.state.load_scenario(scenarios[-1]["scenario_id"])
                elif act.startswith("lvl_"):
                    self.state.scenario_config = generate_scenario(int(act.split("_")[1]))
                    self.state.reset_simulation()
                elif act == "clear_zones":
                    self.state.env.map.set_border_polygon(None)
                    self.state.env.map.set_nfz_polygons([])
                    self.state.scenario_config.border_polygon = None
                    self.state.scenario_config.nfz_polygons = []
                elif act == "view_grid":
                    self.state.show_grid = not self.state.show_grid
                elif act == "view_wez":
                    self.state.show_wez = not self.state.show_wez
                elif act == "view_sensor":
                    self.state.show_sensor = not self.state.show_sensor
                elif act == "view_trails":
                    self.state.show_trajectories = not self.state.show_trajectories
                elif act == "view_labels":
                    self.state.show_labels = not self.state.show_labels
                elif act == "help_toggle":
                    self.show_help_modal = not self.show_help_modal
                self.active_menu = None
                return True

        # Check top menubar titles
        for name, rect in self.menu_rects.items():
            if rect.collidepoint(x, y):
                if name == "Help":
                    self.show_help_modal = not self.show_help_modal
                    self.active_menu = None
                else:
                    self.active_menu = None if self.active_menu == name else name
                return True

        # Clicking outside closes open dropdown
        if self.active_menu is not None:
            self.active_menu = None
        return False

    def render_fps(self, fps: float | None = None) -> None:
        """Render top-right real-time rendering FPS counter."""
        if fps is not None:
            self.last_fps = fps

        fps_text = f"FPS: {self.last_fps:4.1f}"
        fps_surf = self.fps_font.render(fps_text, True, (100, 220, 120))
        self.screen.blit(fps_surf, (WINDOW_WIDTH - fps_surf.get_width() - 14, 8))

    def _render_aar_overlay(self, summary: dict) -> None:
        """Render centered After-Action Review (AAR) modal on mission completion."""
        map_rect = self.map_view.rect
        card_w, card_h = 420, 200
        card = pygame.Rect(
            map_rect.centerx - card_w // 2,
            map_rect.centery - card_h // 2,
            card_w,
            card_h,
        )
        bg = pygame.Surface((card_w, card_h), pygame.SRCALPHA)
        bg.fill((12, 18, 28, 232))
        self.screen.blit(bg, card.topleft)

        winner = str(summary.get("winner") or "DRAW").upper()
        border_col = (56, 189, 248) if winner in ("BLUE", "PEACE_COMPLIANT") else (244, 63, 94) if winner == "RED" else (245, 158, 11)
        pygame.draw.rect(self.screen, border_col, card, 2, border_radius=8)

        header = self.title_font.render(f"MISSION COMPLETE — {winner}", True, border_col)
        self.screen.blit(header, header.get_rect(center=(card.centerx, card.top + 30)))

        lines = [
            f"Time: {summary.get('sim_time_s', 0)}s   |   Step: {summary.get('step', 0)}",
            f"ROE Mode: {str(summary.get('roe_mode', 'war')).upper()}   |   NFZ Viol: {summary.get('nfz_violations', 0)}",
            f"Blue Alive: {summary.get('blue_alive', 0)}/{summary.get('blue_total', 0)}   |   Red Alive: {summary.get('red_alive', 0)}/{summary.get('red_total', 0)}",
            f"Hit Rate — Blue: {summary.get('hit_rate_pct', {}).get('blue', 0)}% | Red: {summary.get('hit_rate_pct', {}).get('red', 0)}%",
            "Click Reset / Play or Load L1-L5 to start next mission.",
        ]
        for idx, line in enumerate(lines):
            surf = self.menu_font.render(line, True, TEXT_COLOR if idx < 4 else TEXT_MUTED_COLOR)
            self.screen.blit(surf, surf.get_rect(center=(card.centerx, card.top + 68 + idx * 24)))
