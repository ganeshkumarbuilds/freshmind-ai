import React, { lazy, Suspense, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  BrowserRouter,
  Routes,
  Route,
  NavLink,
  Navigate,
  Outlet,
  useNavigate,
} from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  LayoutDashboard,
  ChartNoAxesCombined,
  ChartSpline,
  ShoppingBasket,
  ScanSearch,
  FolderOpen,
  ChartBar,
  Settings,
  Menu,
  LogOut,
  PanelLeftClose,
  CalendarDays,
  MessageCircle,
  X,
} from "lucide-react";
import { AuthProvider, useAuth } from "./auth";
import { Brand, Card, Header } from "./components";
import { Home, AuthPage } from "./public";
import { ApiError } from "./api";
import "./styles.css";
const OverviewPage = lazy(() =>
  import("./analytics").then((m) => ({ default: m.OverviewPage })),
);
const Demand = lazy(() =>
  import("./analytics").then((m) => ({ default: m.Demand })),
);
const Forecasts = lazy(() =>
  import("./analytics").then((m) => ({ default: m.Forecasts })),
);
const ModelPerformance = lazy(() =>
  import("./analytics").then((m) => ({ default: m.ModelPerformance })),
);
const Planner = lazy(() =>
  import("./planning").then((m) => ({ default: m.Planner })),
);
const Explain = lazy(() =>
  import("./planning").then((m) => ({ default: m.Explain })),
);
const Scenarios = lazy(() =>
  import("./planning").then((m) => ({ default: m.Scenarios })),
);
const CopilotPage = lazy(() => import("./copilot"));
const links = [
  ["", "Overview", LayoutDashboard],
  ["demand", "Demand analytics", ChartNoAxesCombined],
  ["forecasts", "Forecasts", ChartSpline],
  ["inventory", "Inventory planner", ShoppingBasket],
  ["explain", "Explainable AI", ScanSearch],
  ["copilot", "FreshMind Copilot", MessageCircle],
  ["scenarios", "Saved scenarios", FolderOpen],
  ["performance", "Model performance", ChartBar],
  ["settings", "Settings", Settings],
] as const;
const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 30000,
      retry: (count, error) =>
        count < 1 && (!(error instanceof ApiError) || error.status >= 500),
      refetchOnWindowFocus: false,
    },
    mutations: { retry: false },
  },
});
function Shell() {
  const { user, logout } = useAuth(),
    navigate = useNavigate();
  const [open, setOpen] = useState(false),
    [collapsed, setCollapsed] = useState(false);
  if (!user) return <Navigate to="/login" replace />;
  return (
    <div className={`shell ${collapsed ? "collapsed" : ""}`}>
      <button
        aria-label="Close navigation"
        className={`scrim ${open ? "visible" : ""}`}
        onClick={() => setOpen(false)}
      />
      <aside
        className={`sidebar ${open ? "open" : ""}`}
        onKeyDown={(e) => {
          if (e.key === "Escape") setOpen(false);
        }}
      >
        <div className="sidebar-brand">
          <Brand />
          <button
            className="icon-button mobile-menu"
            aria-label="Close menu"
            onClick={() => setOpen(false)}
          >
            <X size={20} />
          </button>
          <button
            className="icon-button collapse"
            aria-label="Toggle collapsed navigation"
            onClick={() => setCollapsed(!collapsed)}
          >
            <PanelLeftClose size={19} />
          </button>
        </div>
        <div className="nav-caption">WORKSPACE</div>
        <nav aria-label="Planner navigation">
          {links.map(([path, label, Icon]) => (
            <NavLink
              key={path}
              end={!path}
              to={`/app${path ? `/${path}` : ""}`}
              onClick={() => setOpen(false)}
              title={label}
            >
              <Icon size={20} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <span className="green-dot" />
          <span>
            Historical publication
            <br />
            <small>June 6, 2024</small>
          </span>
        </div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <button
            className="icon-button mobile-menu"
            aria-label="Open navigation"
            aria-expanded={open}
            onClick={() => setOpen(!open)}
          >
            <Menu />
          </button>
          <span className="top-date">
            <CalendarDays size={17} /> June 6, 2024{" "}
            <span>· Historical forecast</span>
          </span>
          <div className="row">
            <NavLink
              className="avatar"
              to="/app/settings"
              aria-label="Account settings"
            >
              {user.email[0].toUpperCase()}
            </NavLink>
            <button
              className="icon-button"
              aria-label="Log out"
              onClick={() => {
                void logout()
                  .catch(() => {})
                  .finally(() => navigate("/login"));
              }}
            >
              <LogOut size={20} />
            </button>
          </div>
        </header>
        <main className="content">
          <Suspense
            fallback={
              <div className="skeleton" role="status">
                Loading workspace…
              </div>
            }
          >
            <Outlet />
          </Suspense>
        </main>
        <footer className="app-footer">
          FreshMind AI · Historical research and simulated planning · Normalized
          demand units
        </footer>
      </div>
    </div>
  );
}
function Account() {
  const { user, expires, logout } = useAuth(),
    navigate = useNavigate();
  return (
    <>
      <Header
        title="Settings"
        description="Your account and current planner session."
      />
      <Card title="Account information">
        <dl className="detail-list">
          <div>
            <dt>Email</dt>
            <dd>{user?.email}</dd>
          </div>
          <div>
            <dt>Role</dt>
            <dd>{user?.role}</dd>
          </div>
          <div>
            <dt>Session expiry</dt>
            <dd>
              {expires ? new Date(expires).toLocaleString() : "Unavailable"}
            </dd>
          </div>
        </dl>
        <p>
          Session credentials are held in memory and cleared when you log out or
          reload the application.
        </p>
        <button
          className="button"
          onClick={() =>
            void logout()
              .catch(() => {})
              .finally(() => navigate("/login"))
          }
        >
          Log out
        </button>
      </Card>
    </>
  );
}
export function App() {
  return (
    <Routes>
      <Route path="/" element={<Home />} />
      <Route path="/login" element={<AuthPage key="login" />} />
      <Route path="/register" element={<AuthPage key="register" register />} />
      <Route path="/app" element={<Shell />}>
        <Route index element={<OverviewPage />} />
        <Route path="demand" element={<Demand />} />
        <Route path="forecasts" element={<Forecasts />} />
        <Route path="inventory" element={<Planner />} />
        <Route path="explain" element={<Explain />} />
        <Route path="copilot" element={<CopilotPage />} />
        <Route path="scenarios" element={<Scenarios />} />
        <Route path="performance" element={<ModelPerformance />} />
        <Route path="settings" element={<Account />} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
const root = document.getElementById("root");
if (root)
  createRoot(root).render(
    <React.StrictMode>
      <QueryClientProvider client={queryClient}>
        <BrowserRouter>
          <AuthProvider>
            <App />
          </AuthProvider>
        </BrowserRouter>
      </QueryClientProvider>
    </React.StrictMode>,
  );
