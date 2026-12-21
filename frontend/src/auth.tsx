import {
  createContext,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";
import { useQueryClient } from "@tanstack/react-query";
import { api, onUnauthorized, post, setToken, type User } from "./api";
type Auth = {
  user: User | null;
  login: (email: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
  expires: number | null;
};
const Context = createContext<Auth | null>(null);
export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null),
    [expires, setExpires] = useState<number | null>(null);
  const cache = useQueryClient();
  function clear() {
    setToken(null);
    setUser(null);
    setExpires(null);
    cache.clear();
  }
  useEffect(() => {
    onUnauthorized(clear);
    return () => onUnauthorized(() => {});
  });
  useEffect(() => {
    if (expires) {
      const timer = setTimeout(clear, Math.max(0, expires - Date.now()));
      return () => clearTimeout(timer);
    }
  }, [expires]);
  async function login(email: string, password: string) {
    const result = await post<{ access_token: string; expires_in: number }>(
      "/auth/login",
      { email, password },
    );
    setToken(result.access_token);
    try {
      const me = await api<User>("/auth/me");
      setUser(me);
      setExpires(Date.now() + result.expires_in * 1000);
    } catch (error) {
      clear();
      throw error;
    }
  }
  async function logout() {
    try {
      await post("/auth/logout", {});
    } finally {
      clear();
    }
  }
  return (
    <Context.Provider value={{ user, login, logout, expires }}>
      {children}
    </Context.Provider>
  );
}
export function useAuth() {
  const value = useContext(Context);
  if (!value) throw new Error("Missing authentication provider");
  return value;
}
