# -*- coding: utf-8 -*-
"""
Interfaz gráfica en Python para el
"Modelo de Difusión de Innovaciones en Redes Artísticas"

Versión corregida: se asegura consistencia entre la tabla/gráfica (mean_curve)
y las salidas de subgrafo / activaciones por paso calculando un umbral por
cada tiempo t que aproxima el número acumulado de adoptantes deseado.

MODIFICACIÓN: Se agregaron botones para descargar CSV de nodos y relaciones
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import json
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.optimize import minimize
import scipy.stats as stats
import time
import random
import datetime
import csv  # Importamos csv para manejar archivos CSV

# =========================
# Datos globales
# =========================
nodes = {}      # nodes[id] = {"name": str, "vector": np.array, "categoria": str}
edges = {}      # edges[id] = (i_origin, j_dest, c)
edge_stats = {} # edge_stats[rid] = {"c_norm": float, "r": float}
archivo_actual = None
optimizations = []
simulations = []  # Almacena registros de simulaciones realizadas (análogo a optimizations)

# =========================
# Config / constantes
# =========================
DIMENSIONES_VECTOR = {
    1: "Institución", 2: "Agrupación", 3: "Artista Individual", 4: "Artesano / Visual",
    5: "Música", 6: "Artes Visuales", 7: "Artes Escénicas", 8: "Literatura",
    9: "Tradicional / Folklórico", 10: "Clásico / Académico", 11: "Contemporáneo / Experimental",
    12: "Educativo / Formación", 13: "Gubernamental / Público", 14: "Privado / Independiente",
    15: "Participación en Proyectos"
}
ADOPTER_CATEGORIES = ["Innovador", "Adoptante Temprano", "Mayoría Temprana", "Mayoría Tardía", "Rezagado"]

# Umbral nominal por defecto (no utilizado en la nueva asignación que usa umbrales por t)
ADOPTION_THRESHOLD = 0.5

# =========================
# NUEVAS FUNCIONES PARA DESCARGAR CSV
# =========================

def descargar_nodos_csv():
    """Descarga la lista completa de nodos en formato CSV"""
    if not nodes:
        messagebox.showinfo("Info", "No hay nodos para descargar")
        return
    
    # Pedir al usuario dónde guardar el archivo
    path = filedialog.asksaveasfilename(
        defaultextension=".csv",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        initialfile="nodos_completos.csv"
    )
    
    if not path:
        return  # Usuario canceló
    
    try:
        with open(path, 'w', newline='', encoding='utf-8') as csvfile:
            # Definir los campos del CSV
            fieldnames = ['ID', 'Nombre', 'Categoria'] + [f'Dim_{i}' for i in range(1, 16)]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            # Escribir encabezado
            writer.writeheader()
            
            # Escribir cada nodo
            for node_id, data in nodes.items():
                # Crear diccionario con datos básicos
                row = {
                    'ID': node_id,
                    'Nombre': data['name'],
                    'Categoria': data.get('categoria', '')
                }
                
                # Agregar dimensiones del vector
                vector = data['vector']
                for i, val in enumerate(vector, 1):
                    row[f'Dim_{i}'] = int(val)
                
                writer.writerow(row)
        
        messagebox.showinfo("Éxito", f"Datos de nodos guardados en:\n{path}")
    
    except Exception as e:
        messagebox.showerror("Error", f"No se pudo guardar el archivo CSV:\n{str(e)}")

def descargar_relaciones_csv():
    """Descarga la lista completa de relaciones en formato CSV"""
    if not edges:
        messagebox.showinfo("Info", "No hay relaciones para descargar")
        return
    
    # Asegurarse de que las estadísticas estén calculadas
    if not edge_stats:
        compute_edge_stats()
    
    # Pedir al usuario dónde guardar el archivo
    path = filedialog.asksaveasfilename(
        defaultextension=".csv",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        initialfile="relaciones_completas.csv"
    )
    
    if not path:
        return  # Usuario canceló
    
    try:
        with open(path, 'w', newline='', encoding='utf-8') as csvfile:
            # Definir los campos del CSV
            fieldnames = ['ID', 'Nodo_Origen', 'Nodo_Destino', 'c_ij', 'c_norm', 'r_ij']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            # Escribir encabezado
            writer.writeheader()
            
            # Escribir cada relación
            for rel_id, (origin, dest, c) in edges.items():
                stats_data = edge_stats.get(rel_id, {})
                row = {
                    'ID': rel_id,
                    'Nodo_Origen': origin,
                    'Nodo_Destino': dest,
                    'c_ij': c,
                    'c_norm': f"{stats_data.get('c_norm', 0):.6f}",
                    'r_ij': f"{stats_data.get('r', 0):.6f}"
                }
                writer.writerow(row)
        
        messagebox.showinfo("Éxito", f"Datos de relaciones guardados en:\n{path}")
    
    except Exception as e:
        messagebox.showerror("Error", f"No se pudo guardar el archivo CSV:\n{str(e)}")

# =========================
# Utilidades
# =========================
def dimensiones_activas(vector):
    activas = [f"{i}. {DIMENSIONES_VECTOR[i]}" for i, v in enumerate(vector, start=1) if v == 1]
    return "\n".join(activas) if activas else "Sin dimensiones activas"

def calcular_rij(id_i, id_j):
    if id_i not in nodes or id_j not in nodes:
        return 0.0
    ei = np.asarray(nodes[id_i]['vector'], dtype=float)
    ej = np.asarray(nodes[id_j]['vector'], dtype=float)
    num = float(np.dot(ei, ej))
    den = float(np.linalg.norm(ei) * np.linalg.norm(ej))
    return float(num/den) if den != 0 else 0.0

# =========================
# Guardado / Carga
# =========================
def guardar_proyecto():
    global archivo_actual
    if archivo_actual is None:
        archivo_actual = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON files","*.json")])
    if not archivo_actual:
        return
    data = {
        "nodes": {k: {"name": v["name"], "vector": v["vector"].tolist(), "categoria": v.get("categoria","")} for k,v in nodes.items()},
        "edges": {k: list(v) for k,v in edges.items()},
        "optimizations": optimizations,
        "simulations": simulations
    }
    with open(archivo_actual, "w", encoding="utf8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    messagebox.showinfo("Guardar", "Proyecto guardado correctamente")

def cargar_proyecto():
    global archivo_actual, optimizations, edge_stats, simulations
    path = filedialog.askopenfilename(filetypes=[("JSON files","*.json")])
    if not path:
        return
    with open(path, "r", encoding="utf8") as f:
        data = json.load(f)
    nodes.clear(); edges.clear(); optimizations = []; edge_stats.clear(); simulations = []
    for k, v in data.get("nodes", {}).items():
        cat = v.get("categoria","") if isinstance(v, dict) else ""
        nodes[k] = {"name": v["name"], "vector": np.array(v["vector"], dtype=float), "categoria": cat}
    for k, v in data.get("edges", {}).items():
        edges[k] = (v[0], v[1], int(v[2]))
    optimizations = data.get("optimizations", [])
    simulations = data.get("simulations", [])
    archivo_actual = path
    compute_edge_stats()
        # Actualizar combobox de parámetros si estamos en la interfaz
    try:
        if 'sim_params_cb' in globals() or 'sim_params_cb' in locals():
            refresh_sim_params_combobox()
    except:
        pass
    main_app()

# =========================
# ToolTip
# =========================
class ToolTip:
    def __init__(self, widget, text=""):
        self.widget = widget; self.text = text; self.tipwindow = None
    def show(self, event=None):
        if self.tipwindow or not self.text: return
        x = self.widget.winfo_pointerx() + 15; y = self.widget.winfo_pointery() + 10
        self.tipwindow = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True); tw.wm_geometry(f"+{x}+{y}")
        label = tk.Label(tw, text=self.text, justify='left', background='#ffffe0', relief='solid', borderwidth=1, font=("Arial",9))
        label.pack()
    def hide(self, event=None):
        tw = self.tipwindow; self.tipwindow = None
        if tw: tw.destroy()

# =========================
# Ventanas NODO / RELACION (crear/editar)
# =========================
def ventana_nodo(callback, nodo_id=None):
    w = tk.Toplevel(); w.title("Nodo")
    tk.Label(w, text="ID:").grid(row=0, column=0, sticky="e")
    tk.Label(w, text="Nombre:").grid(row=1, column=0, sticky="e")
    tk.Label(w, text="Categoria:").grid(row=2, column=0, sticky="e")
    tk.Label(w, text="Vector semántico (15 dims):").grid(row=3, column=0, sticky="e")

    id_var = tk.StringVar(value=nodo_id if nodo_id else "")
    name_var = tk.StringVar(); cat_var = tk.StringVar(); vec_var = tk.StringVar()
    if nodo_id and nodo_id in nodes:
        name_var.set(nodes[nodo_id]["name"])
        cat_var.set(nodes[nodo_id].get("categoria","") or ADOPTER_CATEGORIES[0])
        vec_var.set(" ".join(map(str, nodes[nodo_id]["vector"])))

    tk.Entry(w, textvariable=id_var).grid(row=0, column=1)
    tk.Entry(w, textvariable=name_var).grid(row=1, column=1)
    cb_cat = ttk.Combobox(w, values=ADOPTER_CATEGORIES, textvariable=cat_var, state="readonly")
    cb_cat.grid(row=2, column=1)
    if not cat_var.get(): cb_cat.set(ADOPTER_CATEGORIES[0])
    tk.Entry(w, textvariable=vec_var).grid(row=3, column=1)

    def guardar():
        vid = id_var.get().strip()
        if not vid or not name_var.get().strip() or not vec_var.get().strip() or not cat_var.get().strip():
            messagebox.showwarning("Aviso","Complete todos los campos"); return
        try:
            vec = np.array(list(map(float, vec_var.get().split())), dtype=float)
            if len(vec) != 15: raise ValueError
        except:
            messagebox.showwarning("Aviso","Vector semántico debe tener 15 números"); return
        nodes[vid] = {"name": name_var.get().strip(), "vector": vec, "categoria": cat_var.get().strip()}
        callback(); w.destroy()

    tk.Button(w, text="Guardar", command=guardar).grid(row=4, column=0, columnspan=2, pady=10)

def ventana_relacion(callback, rel_id=None):
    w = tk.Toplevel(); w.title("Relación")
    tk.Label(w, text="ID:").grid(row=0, column=0, sticky="e")
    tk.Label(w, text="Nodo i (origen):").grid(row=1, column=0, sticky="e")
    tk.Label(w, text="Nodo j (destino):").grid(row=2, column=0, sticky="e")
    tk.Label(w, text="cij:").grid(row=3, column=0, sticky="e")

    id_var = tk.StringVar(value=rel_id if rel_id else ""); i_var = tk.StringVar(); j_var = tk.StringVar(); c_var = tk.StringVar()
    if rel_id and rel_id in edges:
        i_var.set(edges[rel_id][0]); j_var.set(edges[rel_id][1]); c_var.set(str(edges[rel_id][2]))

    nodos_lista = [f"{k} - {v['name']}" for k,v in nodes.items()]
    cb_i = ttk.Combobox(w, values=nodos_lista, textvariable=i_var); cb_j = ttk.Combobox(w, values=nodos_lista, textvariable=j_var)
    cb_i.grid(row=1, column=1); cb_j.grid(row=2, column=1)
    tk.Entry(w, textvariable=id_var).grid(row=0, column=1); tk.Entry(w, textvariable=c_var).grid(row=3, column=1)

    def guardar():
        vid = id_var.get().strip()
        if not vid or not i_var.get() or not j_var.get() or not c_var.get():
            messagebox.showwarning("Aviso","Complete todos los campos"); return
        try:
            cij = int(c_var.get())
        except:
            messagebox.showwarning("Aviso","cij debe ser un número entero"); return
        i_id = i_var.get().split(" - ")[0]; j_id = j_var.get().split(" - ")[0]
        edges[vid] = (i_id, j_id, cij)
        edge_stats.pop(vid, None)
        callback(); w.destroy()

    tk.Button(w, text="Guardar", command=guardar).grid(row=4, column=0, columnspan=2, pady=10)

# =========================
# Cálculo / sincronización de stats de aristas
# =========================
def compute_edge_stats():
    global edge_stats
    edge_stats.clear()
    if not edges:
        return
    max_c = 0
    for (_, _, c) in edges.values():
        if c > max_c: max_c = c
    for rid, (origin, dest, c) in edges.items():
        c_norm = c / max_c if max_c != 0 else 0.0
        if origin in nodes and dest in nodes:
            r_val = calcular_rij(dest, origin)
        else:
            r_val = 0.0
        edge_stats[rid] = {"c_norm": float(c_norm), "r": float(r_val)}

# =========================
# Construcción de W
# =========================
def build_weight_matrix(alpha, beta):
    node_list = list(nodes.keys())
    n = len(node_list)
    idx = {node_list[i]: i for i in range(n)}
    if not edge_stats:
        compute_edge_stats()
    C = np.zeros((n, n), dtype=float)
    R = np.zeros((n, n), dtype=float)
    for rid, (origin, dest, c) in edges.items():
        if origin not in idx or dest not in idx: continue
        i = idx[dest]; j = idx[origin]
        c_norm = float(edge_stats.get(rid, {}).get('c_norm', 0.0))
        r_val = float(edge_stats.get(rid, {}).get('r', 0.0))
        C[i, j] = c_norm
        R[i, j] = r_val
    tildeW = alpha * C + beta * R
    W = np.zeros_like(tildeW)
    row_sums = tildeW.sum(axis=1)
    for i in range(n):
        s = row_sums[i]
        if s > 0:
            W[i, :] = tildeW[i, :] / s
        else:
            W[i, :] = 0.0
    return W, node_list, idx

def build_weight_matrix_active(alpha, beta, active_edge_ids, node_subset=None):
    if node_subset is None:
        node_list = list(nodes.keys())
    else:
        node_list = list(node_subset)
    n = len(node_list)
    idx = {node_list[i]: i for i in range(n)}
    if not edge_stats:
        compute_edge_stats()
    C = np.zeros((n, n), dtype=float)
    R = np.zeros((n, n), dtype=float)
    for rid in active_edge_ids:
        if rid not in edges: continue
        origin, dest, c = edges[rid]
        if origin not in idx or dest not in idx: continue
        i = idx[dest]; j = idx[origin]
        c_norm = float(edge_stats.get(rid, {}).get('c_norm', 0.0))
        r_val = float(edge_stats.get(rid, {}).get('r', 0.0))
        C[i, j] = c_norm
        R[i, j] = r_val
    tildeW = alpha * C + beta * R
    W = np.zeros_like(tildeW)
    row_sums = tildeW.sum(axis=1)
    for i in range(n):
        s = row_sums[i]
        if s > 0:
            W[i, :] = tildeW[i, :] / s
        else:
            W[i, :] = 0.0
    return W, node_list, idx

# =========================
# Simulación discreta
# =========================
def simulate_curve(p, q, alpha, beta, T, weekly_relations=None, population_nodes=None, initial_fraction=None, initial_mode='seed', seed_nodes=None):
    if not nodes:
        return np.array([]), []

    if weekly_relations is None:
        weekly_sets = []
    else:
        weekly_sets = []
        for week_entries in weekly_relations:
            if week_entries is None:
                weekly_sets.append(set())
            else:
                weekly_sets.append(set([str(x).strip() for x in week_entries if str(x).strip() != ""]))
        if len(weekly_sets) < T:
            weekly_sets.extend([set() for _ in range(T - len(weekly_sets))])

    if population_nodes:
        node_list = list(population_nodes)
    else:
        pop_nodes = set()
        for week_set in weekly_sets:
            for rid in week_set:
                if rid in edges:
                    origin, dest, _ = edges[rid]
                    pop_nodes.add(origin); pop_nodes.add(dest)
        node_list = sorted(pop_nodes) if pop_nodes else list(nodes.keys())

    n = len(node_list)
    if n == 0:
        return np.array([]), []

    idx = {node_list[i]: i for i in range(n)}
    p_vec = np.full(n, float(p))
    q_vec = np.full(n, float(q))
    F = np.zeros((n, T), dtype=float)

    seed_set = set([s for s in (seed_nodes or []) if s in idx])
    if seed_set:
        for node in idx.keys():
            if node in seed_set:
                F[idx[node], 0] = 1.0
            else:
                F[idx[node], 0] = 0.0
    else:
        if initial_fraction is not None:
            init_val = float(initial_fraction)
            init_val = np.clip(init_val, 0.0, 1.0)
        else:
            init_val = 0.0

        if initial_mode == 'uniform_population' or not weekly_relations:
            F[:, 0] = init_val
        else:
            seed_edge_ids = weekly_sets[0] if weekly_sets else set()
            seed_nodes_detected = set()
            for rid in seed_edge_ids:
                if rid in edges:
                    o, d, _ = edges[rid]
                    if o in idx: seed_nodes_detected.add(o)
                    if d in idx: seed_nodes_detected.add(d)
            s = len(seed_nodes_detected)
            if s == 0:
                F[:, 0] = init_val
            else:
                val_semilla = (init_val * n) / s
                if val_semilla <= 1.0:
                    x_seed = val_semilla
                    x_nonseed = 0.0
                else:
                    x_seed = 1.0
                    if n - s > 0:
                        deficit = init_val - (s * x_seed) / n
                        x_nonseed = (n * deficit) / (n - s)
                        x_nonseed = np.clip(x_nonseed, 0.0, 1.0)
                    else:
                        x_nonseed = 0.0
                for node in idx.keys():
                    if node in seed_nodes_detected:
                        F[idx[node], 0] = x_seed
                    else:
                        F[idx[node], 0] = x_nonseed

    if np.all(F[:,0] == 0):
        F[:,0] = np.clip(F[:,0] + 1e-6, 0.0, 1.0)

    active_set = set()
    last_active_frozenset = frozenset()
    last_W = None

    for t in range(T-1):
        new_ids = weekly_sets[t] if t < len(weekly_sets) else set()
        new_ids_valid = {rid for rid in new_ids if rid in edges}
        if new_ids_valid:
            active_set.update(new_ids_valid)
        if not active_set:
            W_t = np.zeros((n, n), dtype=float)
        else:
            frozen = frozenset(active_set)
            if frozen == last_active_frozenset and last_W is not None:
                W_t = last_W
            else:
                W_t, _, _ = build_weight_matrix_active(alpha, beta, active_set, node_subset=node_list)
                last_W = W_t.copy()
                last_active_frozenset = frozen

        Ft = F[:, t]
        influence = W_t.dot(Ft)
        incremento = (1.0 - Ft) * (p_vec + q_vec * influence)
        F[:, t+1] = Ft + incremento
        F[:, t+1] = np.clip(F[:, t+1], 0.0, 1.0)

    return F, node_list

# =========================
# Parseo utilidades
# =========================
def parse_series(text):
    if text is None:
        return []
    parts = []
    txt = text.replace(",", " ").strip()
    for token in txt.split():
        try:
            parts.append(float(token))
        except:
            continue
    return parts

def parse_weekly_relations(text):
    if text is None:
        return None
    raw_lines = text.splitlines()
    while raw_lines and raw_lines[-1].strip() == "":
        raw_lines.pop()
    if not raw_lines:
        return None
    weekly = []
    for ln in raw_lines:
        ln_stripped = ln.strip()
        if ln_stripped == "":
            weekly.append([])
            continue
        ln2 = ln_stripped.replace(",", " ")
        ids = [tok for tok in ln2.split() if tok != ""]
        weekly.append(ids)
    return weekly

# =========================
# Optimización (funciones auxiliares)
# =========================
def refine_with_local(x0, objective_fn, bounds, maxiter_local=500):
    t0 = time.time()
    try:
        res = minimize(objective_fn, x0, method='L-BFGS-B', bounds=bounds, options={'maxiter':maxiter_local, 'ftol':1e-9})
    except Exception as e:
        return None, time.time() - t0
    return res, time.time() - t0

def make_objective_for_series(fi_target_norm, T, weekly_relations, population_nodes, w_arr, lambda_reg, force_alpha_plus_beta_one, alpha_min):
    fi_target_norm = np.asarray(fi_target_norm, dtype=float)
    T = int(T)
    def objective(x):
        try:
            p = float(x[0]); q = float(x[1]); gamma = float(x[2])
        except:
            return 1e6
        if not np.isfinite(p) or not np.isfinite(q):
            return 1e6
        p = max(0.0, p); q = max(0.0, q)
        gamma = np.clip(gamma, 0.0, 1.0)
        if force_alpha_plus_beta_one:
            alpha = float(alpha_min + (1.0 - 2.0*alpha_min) * gamma)
            beta = float(1.0 - alpha)
        else:
            alpha = float(gamma)
            beta = float(1.0 - alpha)
        sim_res = simulate_curve(p, q, alpha, beta, T, weekly_relations=weekly_relations, population_nodes=population_nodes, initial_fraction=float(fi_target_norm[0]) if fi_target_norm.size>0 else 0.0, initial_mode='uniform_population')
        if sim_res is None:
            return 1e6
        F_sim, _ = sim_res
        mean_curve = np.mean(F_sim, axis=0) if F_sim.size>0 else None
        if mean_curve is None or not np.all(np.isfinite(mean_curve)):
            return 1e6
        diff = mean_curve - fi_target_norm
        mse = float(np.mean(diff**2))
        reg = 0.5 * float(lambda_reg) * (p**2 + q**2 + gamma**2)
        return mse + reg
    return objective

def optimize_lbfgsb_for_series(fi_series, t_series, weekly_relations=None, population_nodes=None,
                               lambda_reg=1e-3, force_alpha_plus_beta_one=True, alpha_min=0.001,
                               x0=None, bounds=None, maxiter=500, final_weight=100.0):
    """
    Wrapper que ejecuta L-BFGS-B sobre el objetivo para una serie Fi y devuelve
    parámetros óptimos + métricas (RMSE, R2, L2, MSE) en escala normalizada y original.

    Requiere que exista `make_objective_for_series`, `refine_with_local` y `simulate_curve`
    definidos en el mismo módulo (como en Modelo_3.py).
    """
    # --- Entradas / verificación simple
    fi_raw = np.asarray(fi_series, dtype=float)
    if fi_raw.size == 0:
        raise ValueError("fi_series vacío")
    T = int(len(t_series))

    # Normalización min-max (igual que en run_optimization_and_show)
    Fmin = float(np.nanmin(fi_raw))
    Fmax = float(np.nanmax(fi_raw))
    if abs(Fmax - Fmin) > 1e-12:
        fi_norm = (fi_raw - Fmin) / (Fmax - Fmin)
    else:
        fi_norm = np.zeros_like(fi_raw)
    fi_norm = np.clip(fi_norm, 0.0, 1.0)

    # Pesos (si se quiere penalizar más el último punto)
    w_arr = np.ones(T, dtype=float)
    try:
        final_w = float(final_weight)
        if final_w < 0: final_w = 1.0
    except:
        final_w = 100.0
    w_arr[-1] = final_w

    # Bounds y x0 por defecto compatibles con tu reparametrización
    if bounds is None:
        bounds = [(1e-8, 1.0), (1e-8, 10.0), (0.0, 1.0)]  # p, q, gamma
    if x0 is None:
        x0 = np.array([1e-3, 0.1, 0.5])

    # Construir objetivo (usa la función que ya tienes)
    objective = make_objective_for_series(fi_norm, T, weekly_relations, population_nodes, w_arr,
                                          lambda_reg, force_alpha_plus_beta_one, alpha_min)

    # Ejecutar L-BFGS-B
    res, elapsed = refine_with_local(x0, objective, bounds, maxiter_local=maxiter)
    if res is None:
        return {"success": False, "message": "Optimización local falló"}

    # Extraer parámetros y reparametrizar a (alpha,beta)
    p_opt, q_opt, gamma_opt = map(float, res.x[:3])
    if force_alpha_plus_beta_one:
        alpha_opt = float(alpha_min + (1.0 - 2.0*alpha_min) * gamma_opt)
        beta_opt = float(1.0 - alpha_opt)
    else:
        alpha_opt = float(gamma_opt); beta_opt = float(1.0 - alpha_opt)

    # Simular con parámetros encontrados
    sim_res = simulate_curve(p_opt, q_opt, alpha_opt, beta_opt, T,
                             weekly_relations=weekly_relations,
                             population_nodes=population_nodes,
                             initial_fraction=float(fi_norm[0]) if fi_norm.size>0 else 0.0,
                             initial_mode='seed')
    if sim_res is None:
        return {"success": False, "message": "Simulación con parámetros óptimos falló"}
    F_sim, node_list = sim_res
    mean_curve_opt = np.mean(F_sim, axis=0)

    # Métricas en escala normalizada
    y_true_norm = fi_norm
    y_pred_norm = mean_curve_opt
    resid_norm = y_true_norm - y_pred_norm

    mse_norm = float(np.mean(resid_norm**2)) if resid_norm.size>0 else float('nan')
    rmse_norm = float(np.sqrt(mse_norm)) if resid_norm.size>0 else float('nan')
    l2_norm = float(np.linalg.norm(resid_norm)) if resid_norm.size>0 else float('nan')
    # R^2 (manejo si SS_tot == 0)
    y_mean_norm = float(np.mean(y_true_norm)) if y_true_norm.size>0 else 0.0
    ss_tot = float(np.sum((y_true_norm - y_mean_norm)**2)) if y_true_norm.size>0 else 0.0
    ss_res = float(np.sum(resid_norm**2)) if resid_norm.size>0 else 0.0
    r2_norm = float(1.0 - ss_res/ss_tot) if ss_tot > 0 else float('nan')

    # Métricas en escala original (des-normalizando la predicción)
    mean_curve_original = mean_curve_opt * (Fmax - Fmin) + Fmin
    y_true_orig = fi_raw
    y_pred_orig = mean_curve_original
    resid_orig = y_true_orig - y_pred_orig
    mse_orig = float(np.mean(resid_orig**2)) if resid_orig.size>0 else float('nan')
    rmse_orig = float(np.sqrt(mse_orig)) if resid_orig.size>0 else float('nan')
    l2_orig = float(np.linalg.norm(resid_orig)) if resid_orig.size>0 else float('nan')

    # Preparar salida
    result = {
        "success": True,
        "elapsed_time": elapsed,
        "res_scipy": res,
        "params_opt": {"p": p_opt, "q": q_opt, "alpha": alpha_opt, "beta": beta_opt, "gamma": gamma_opt},
        "mean_curve_norm": mean_curve_opt,
        "mean_curve_original": mean_curve_original,
        "metrics": {
            "MSE_norm": mse_norm,
            "RMSE_norm": rmse_norm,
            "L2_norm": l2_norm,
            "R2_norm": r2_norm,
            "MSE_orig": mse_orig,
            "RMSE_orig": rmse_orig,
            "L2_orig": l2_orig
        }
    }
    return result

# =========================
# Residual bootstrap (opcional)
# =========================
def residual_bootstrap(opt_record, weekly_relations, population_nodes, n_boot=100, local_maxiter=200, lambda_reg=1e-3, force_alpha_plus_beta_one=True, alpha_min=0.001, verbose=False):
    fi_norm = np.array(opt_record['fi_obs_normalized'], dtype=float)
    pred0 = np.array(opt_record['mean_curve_opt'], dtype=float)
    resid = fi_norm - pred0
    T = len(fi_norm)
    w_arr = np.ones(T)
    w_arr[-1] = float(opt_record.get('final_weight', 1.0))
    params_boot = []
    preds_boot = []
    for b in range(n_boot):
        resampled = np.random.choice(resid, size=resid.size, replace=True)
        y_star = pred0 + resampled
        objective_star = make_objective_for_series(y_star, T, weekly_relations, population_nodes, w_arr, lambda_reg, force_alpha_plus_beta_one, alpha_min)
        bounds = [(1e-8, 1.0), (1e-8, 10.0), (0.0, 1.0)]
        p0 = opt_record['params_opt'].get('p', 0.001)
        q0 = opt_record['params_opt'].get('q', 0.1)
        alpha0 = opt_record['params_opt'].get('alpha', 0.5)
        if force_alpha_plus_beta_one:
            gamma0 = (alpha0 - alpha_min) / (1.0 - 2.0*alpha_min) if (1.0 - 2.0*alpha_min) != 0 else 0.5
        else:
            gamma0 = alpha0
        x0 = [max(bounds[0][0], min(bounds[0][1], p0)), max(bounds[1][0], min(bounds[1][1], q0)), np.clip(gamma0, 0.0, 1.0)]
        res_local, _ = refine_with_local(x0, objective_star, bounds, maxiter_local=local_maxiter)
        if res_local is None:
            continue
        p_b, q_b, gamma_b = map(float, res_local.x[:3])
        if force_alpha_plus_beta_one:
            alpha_b = float(alpha_min + (1.0 - 2.0*alpha_min) * gamma_b)
            beta_b = float(1.0 - alpha_b)
        else:
            alpha_b = float(gamma_b); beta_b = float(1.0 - alpha_b)
        sim_b, _ = simulate_curve(p_b, q_b, alpha_b, beta_b, T, weekly_relations=weekly_relations, population_nodes=population_nodes, initial_fraction=float(y_star[0]) if y_star.size>0 else 0.0, initial_mode='uniform_population')
        if sim_b is None:
            continue
        mean_b = np.mean(sim_b, axis=0)
        params_boot.append([p_b, q_b, alpha_b])
        preds_boot.append(mean_b)
        if verbose and (b % 10 == 0):
            print(f"Bootstrap {b}/{n_boot} completado")
    return np.array(params_boot), np.array(preds_boot)

# =========================
# Métricas adicionales
# =========================
def extra_metrics(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    mae = np.mean(np.abs(y_true - y_pred))
    try:
        r, _ = stats.pearsonr(y_true, y_pred)
    except Exception:
        r = float('nan')
    return {'MAE': mae, 'Pearson_r': r}

# =========================
# Función de optimización principal
# =========================
def run_optimization_and_show(project_id, project_name, t_series, fi_series, timescale,
                              lambda_reg=1e-3, maxiter=200,
                              force_alpha_plus_beta_one=True,
                              multistart_runs=10,
                              weekly_relations=None,
                              final_weight=100.0):
    if len(t_series) != len(fi_series):
        messagebox.showwarning("Error", "Las series t y Fi deben tener la misma longitud")
        return None
    if any(f < 0 for f in fi_series):
        messagebox.showwarning("Error", "Los valores de Fi no pueden ser negativos")
        return None

    fi_raw = np.array(fi_series, dtype=float)
    if fi_raw.size == 0:
        messagebox.showwarning("Error", "Serie Fi vacía")
        return None
    Fmin = float(np.nanmin(fi_raw))
    Fmax = float(np.nanmax(fi_raw))
    if abs(Fmax - Fmin) > 1e-12:
        fi_norm = (fi_raw - Fmin) / (Fmax - Fmin)
    else:
        fi_norm = np.zeros_like(fi_raw)
    fi_norm = np.clip(fi_norm, 0.0, 1.0)

    population_nodes = None
    if weekly_relations:
        pop_nodes = set()
        for week in weekly_relations:
            for rid in week:
                if rid in edges:
                    origin, dest, _ = edges[rid]
                    pop_nodes.add(origin); pop_nodes.add(dest)
        if pop_nodes:
            population_nodes = sorted(pop_nodes)
        else:
            messagebox.showwarning("Aviso", "No se detectaron nodos válidos en weekly_relations.")
            return None

    if not nodes:
        messagebox.showwarning("Error", "No hay nodos en la red")
        return None

    T = len(t_series)
    try:
        final_w = float(final_weight)
        if final_w < 0: final_w = 1.0
    except:
        final_w = 100.0
    w_arr = np.ones(T, dtype=float); w_arr[-1] = final_w

    alpha_min = 0.001
    bounds = [(1e-8, 1.0), (1e-8, 10.0), (0.0, 1.0)]

    objective_main = make_objective_for_series(fi_norm, T, weekly_relations, population_nodes, w_arr, lambda_reg, force_alpha_plus_beta_one, alpha_min)

    x0 = np.array([1e-3, 0.1, 0.5])
    res_local, t_local = refine_with_local(x0, objective_main, bounds, maxiter_local=maxiter)
    if res_local is None:
        messagebox.showwarning("Aviso", "Optimización local (L-BFGS-B) falló")
        return None
    best_res = res_local

    p_opt, q_opt, gamma_opt = map(float, best_res.x[:3])
    if force_alpha_plus_beta_one:
        alpha_opt = float(alpha_min + (1.0 - 2.0*alpha_min) * gamma_opt)
        beta_opt = float(1.0 - alpha_opt)
    else:
        alpha_opt = float(gamma_opt); beta_opt = float(1.0 - alpha_opt)

    sim_res = simulate_curve(p_opt, q_opt, alpha_opt, beta_opt, T, weekly_relations=weekly_relations, population_nodes=population_nodes, initial_fraction=float(fi_norm[0]) if fi_norm.size>0 else 0.0, initial_mode='seed')
    if sim_res is None:
        messagebox.showwarning("Aviso", "Simulación con parámetros óptimos falló")
        return None
    F_sim, node_list = sim_res
    mean_curve_opt = np.mean(F_sim, axis=0)
    y_true_norm = fi_norm; y_pred_norm = mean_curve_opt
    resid_norm = y_true_norm - y_pred_norm
    ss_res_norm = np.sum(resid_norm**2)
    mse_val_norm = float(np.mean(resid_norm**2)) if resid_norm.size>0 else float('nan')
    rmse_norm = float(np.sqrt(mse_val_norm)) if resid_norm.size>0 else float('nan')
    y_mean_norm = float(np.mean(y_true_norm)) if y_true_norm.size>0 else 0.0
    ss_tot_norm = float(np.sum((y_true_norm - y_mean_norm)**2)) if y_true_norm.size>0 else 0.0
    r2_norm = float(1.0 - ss_res_norm/ss_tot_norm) if ss_tot_norm > 0 else float('nan')
    l2_norm = float(np.linalg.norm(resid_norm)) if resid_norm.size>0 else float('nan')

    mean_curve_original = mean_curve_opt * (Fmax - Fmin) + Fmin
    y_true_original = fi_raw; y_pred_original = mean_curve_original
    resid_original = y_true_original - y_pred_original
    mse_original = float(np.mean(resid_original**2)) if resid_original.size>0 else float('nan')
    rmse_original = float(np.sqrt(mse_original)) if resid_original.size>0 else float('nan')

    opt_record = {
        "project_id": project_id,
        "project_name": project_name,
        "timescale": timescale,
        "t": t_series,
        "fi_raw": fi_raw.tolist(),
        "fi_obs_normalized": fi_norm.tolist(),
        "Fmin": Fmin,
        "Fmax": Fmax,
        "params_opt": {"p": p_opt, "q": q_opt, "alpha": alpha_opt, "beta": beta_opt, "gamma": gamma_opt},
        "mean_curve_opt": mean_curve_opt.tolist(),
        "metrics": {
            "RMSE_norm": rmse_norm,
            "R2_norm": r2_norm,
            "L2_norm_norm": l2_norm,
            "MSE_norm": mse_val_norm,
            "SS_res_norm": ss_res_norm,
            "SS_tot_norm": ss_tot_norm,
            "RMSE_original": rmse_original,
            "MSE_original": mse_original
        },
        "history": {'x': [], 'f': []},
        "reparam_alpha_plus_beta_one": bool(force_alpha_plus_beta_one),
        "multistart_runs": multistart_runs,
        "normalization_method": "min-max",
        "model_type": "Red estática global (subgrafo tratado como población si weekly_relations provisto)",
        "network_stats": {
            "num_nodes": len(nodes),
            "num_edges": len(edges),
            "edge_stats_computed": len(edge_stats) > 0
        },
        "weekly_relations": weekly_relations if weekly_relations is not None else [],
        "final_weight": float(final_w),
        "enforce_initial_equal": True
    }

    optimizations.append(opt_record)
    return opt_record, True

# =========================
# === SIMULACIÓN: utilidades y almacenamiento
# =========================
def build_preferential_weekly_relations(selected_dims, core_nodes, T, expand=False, affinity_threshold=0.0):
    dims_idx = [d-1 for d in selected_dims if 1 <= d <= 15]
    weekly = []
    edge_aff = {}
    for rid, (o, d, c) in edges.items():
        if o in nodes and d in nodes and dims_idx:
            vo = np.asarray(nodes[o]['vector'], dtype=float)[dims_idx]
            vd = np.asarray(nodes[d]['vector'], dtype=float)[dims_idx]
            den = np.linalg.norm(vo) * np.linalg.norm(vd)
            aff = float(np.dot(vo, vd) / den) if den != 0 else 0.0
        else:
            aff = float(edge_stats.get(rid, {}).get('r', 0.0))
        edge_aff[rid] = aff

    base_set = set()
    for rid, (o, d, c) in edges.items():
        if (o in core_nodes) or (d in core_nodes) or (edge_aff.get(rid,0.0) >= affinity_threshold):
            base_set.add(rid)

    base_set_core = set()
    base_set_others = set()
    for rid in base_set:
        o, d, c = edges[rid]
        if (o in core_nodes) and (d in core_nodes):
            base_set_core.add(rid)
        else:
            base_set_others.add(rid)

    if not expand:
        weekly.append(list(base_set_core))
        for _ in range(max(0, T-1)):
            weekly.append(list(base_set_core.union(base_set_others)))
        return weekly

    active_nodes = set(core_nodes)
    active_edges = set()
    for t in range(T):
        for rid, (o, d, c) in edges.items():
            if rid in active_edges: continue
            if (o in active_nodes) or (d in active_nodes):
                if edge_aff.get(rid,0.0) >= affinity_threshold:
                    active_edges.add(rid)
                    active_nodes.add(o); active_nodes.add(d)
                elif rid in base_set_core:
                    active_edges.add(rid); active_nodes.add(o); active_nodes.add(d)
                elif rid in base_set_others and (o in active_nodes or d in active_nodes):
                    active_edges.add(rid); active_nodes.add(o); active_nodes.add(d)
        weekly.append(list(active_edges.copy()))
    return weekly

def run_simulation_and_store(sim_id, sim_name, selected_dims, core_nodes, scale, duration, params, mercado_potencial_frac=1.0, affinity_threshold=0.0, expand=False):
    T = int(duration)
    weekly_rel = build_preferential_weekly_relations(selected_dims, set(core_nodes), T, expand=expand, affinity_threshold=affinity_threshold)
    p = float(params.get('p', 0.001)); q = float(params.get('q', 0.1))
    alpha = float(params.get('alpha', 0.5)); beta = float(params.get('beta', 0.5))
    pop_nodes = set()
    for week in weekly_rel:
        for rid in week:
            if rid in edges:
                o,d,_ = edges[rid]; pop_nodes.add(o); pop_nodes.add(d)
    pop_nodes.update(core_nodes)
    if pop_nodes:
        population_nodes = sorted(pop_nodes)
    else:
        population_nodes = sorted(nodes.keys())

    # === MODIFICACIÓN: Mercado potencial ===
    n_total = len(population_nodes)
    # Seleccionar aleatoriamente nodos que pertenecen al mercado potencial
    mercado_potencial_frac = float(mercado_potencial_frac)
    if mercado_potencial_frac < 0:
        mercado_potencial_frac = 0.0
    elif mercado_potencial_frac > 1:
        mercado_potencial_frac = 1.0
    
    # Número de nodos en el mercado potencial
    M = int(round(mercado_potencial_frac * n_total))
    
    # Si M = 0, no hay mercado potencial
    if M == 0:
        messagebox.showwarning("Mercado Potencial", "El mercado potencial es 0. No se puede realizar simulación.")
        return None
    
    # Seleccionar aleatoriamente M nodos del total
    mercado_nodes = random.sample(population_nodes, M) if M < n_total else population_nodes.copy()
    mercado_nodes_set = set(mercado_nodes)
    
    # Simulación sobre toda la población, pero el análisis se enfoca en el mercado potencial
    F_sim, node_list = simulate_curve(p, q, alpha, beta, T, weekly_relations=weekly_rel, population_nodes=population_nodes, initial_fraction=None, initial_mode='seed', seed_nodes=core_nodes)
    
    # Obtener índices de nodos del mercado potencial
    idx_mercado = [i for i, nid in enumerate(node_list) if nid in mercado_nodes_set]
    
    # Calcular curva media solo sobre el mercado potencial
    if idx_mercado:
        mean_curve = np.mean(F_sim[idx_mercado, :], axis=0) if F_sim.size>0 else np.zeros(T)
    else:
        mean_curve = np.zeros(T)

    # --- LÓGICA CORREGIDA: Calcular adoption_week consistentemente con mean_curve ---
    adoption_week = {}

    if M > 0 and idx_mercado:
        # 1. Calcular número deseado de adoptantes acumulados por tiempo (en el mercado potencial)
        desired_cum = [int(round(mean_curve[t] * M)) for t in range(T)]
        
        # 2. Inicializar array de adopción para nodos del mercado potencial
        adopted_at = np.full(M, -1, dtype=int)
        
        # 3. Para cada tiempo t, asignar los nodos con mayor F[i,t] que aún no han adoptado
        for t in range(T):
            # Número de nuevos adoptantes necesarios en este tiempo
            if t == 0:
                needed = desired_cum[t]
            else:
                needed = desired_cum[t] - desired_cum[t-1]
            
            if needed <= 0:
                continue
                
            # Encontrar nodos no adoptados en el mercado potencial
            not_adopted_idx = np.where(adopted_at == -1)[0]
            if len(not_adopted_idx) == 0:
                break
                
            # Mapear índices locales a índices globales
            global_idx = [idx_mercado[i] for i in not_adopted_idx]
            
            # Ordenar nodos no adoptados por F[i,t] descendente
            values = F_sim[global_idx, t]
            order = np.argsort(values)[::-1]
            
            # Asignar los 'needed' nodos con valores más altos
            to_assign = min(needed, len(not_adopted_idx))
            for j in range(to_assign):
                local_idx = not_adopted_idx[order[j]]
                adopted_at[local_idx] = t
        
        # 4. Mapear a dictionary (solo nodos del mercado potencial)
        for i, local_idx in enumerate(range(len(idx_mercado))):
            node_id = node_list[idx_mercado[local_idx]]
            adoption_week[node_id] = int(adopted_at[local_idx])
        
        # 5. Verificación y ajuste por redondeo
        actual_cum = np.zeros(T, dtype=int)
        for week in adoption_week.values():
            if week != -1 and week < T:
                actual_cum[week] += 1
        actual_cum = np.cumsum(actual_cum)
        
        # Ajustar si hay discrepancias por redondeo
        for t in range(T):
            diff = desired_cum[t] - actual_cum[t]
            if diff > 0:
                # Encontrar nodos no adoptados con mayor F[i,t]
                not_adopted_idx = np.where(adopted_at == -1)[0]
                if len(not_adopted_idx) > 0:
                    global_idx = [idx_mercado[i] for i in not_adopted_idx]
                    values = F_sim[global_idx, t]
                    order = np.argsort(values)[::-1]
                    to_assign = min(diff, len(not_adopted_idx))
                    for j in range(to_assign):
                        local_idx = not_adopted_idx[order[j]]
                        adopted_at[local_idx] = t
                        # Actualizar adoption_week
                        node_id = node_list[idx_mercado[local_idx]]
                        adoption_week[node_id] = t
            elif diff < 0:
                # Demasiados nodos asignados a este tiempo, mover algunos al siguiente
                excess = -diff
                # Encontrar nodos asignados a este tiempo con menor F[i,t]
                adopted_this_time_idx = np.where(adopted_at == t)[0]
                if len(adopted_this_time_idx) > 0:
                    global_idx = [idx_mercado[i] for i in adopted_this_time_idx]
                    values = F_sim[global_idx, t]
                    order = np.argsort(values)  # Orden ascendente (menores primero)
                    to_move = min(excess, len(adopted_this_time_idx))
                    for j in range(to_move):
                        local_idx = adopted_this_time_idx[order[j]]
                        # Mover al siguiente tiempo si existe, o dejar como -1 si no
                        if t + 1 < T:
                            adopted_at[local_idx] = t + 1
                            node_id = node_list[idx_mercado[local_idx]]
                            adoption_week[node_id] = t + 1
                        else:
                            adopted_at[local_idx] = -1
                            node_id = node_list[idx_mercado[local_idx]]
                            adoption_week[node_id] = -1
    
    # Todos los nodos que no están en el mercado potencial tienen adoption_week = -1 (nunca adoptan)
    for nid in population_nodes:
        if nid not in adoption_week:
            adoption_week[nid] = -1

    sim_rec = {
        "sim_id": sim_id,
        "sim_name": sim_name,
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "selected_dims": selected_dims,
        "core_nodes": list(core_nodes),
        "scale": scale,
        "duration": T,
        "params": {"p": p, "q": q, "alpha": alpha, "beta": beta},
        "mercado_potencial_frac": mercado_potencial_frac,
        "mercado_potencial_nodes": mercado_nodes,
        "weekly_relations": weekly_rel,
        "population_nodes": population_nodes if population_nodes else [],
        "F_sim": F_sim.tolist(),
        "mean_curve": mean_curve.tolist(),
        "node_list": node_list,
        "adoption_week": adoption_week,
        "adoption_threshold_description": f"Se asignaron nodos a cada tiempo t basado en mean_curve[t]*M adoptantes acumulados (M={M} nodos en mercado potencial)",
        "adoption_threshold_nominal": ADOPTION_THRESHOLD
    }
    simulations.append(sim_rec)
    return sim_rec

# =========================
# Interfaz principal (nodos, relaciones, optimización, simulación)
# =========================
def main_app():
    root = tk.Tk(); root.title("Modelo de Difusión de Innovaciones en Redes Artísticas - Red Estática Global"); root.geometry("1400x780")

    # =========================
    # FUNCIONES PARA MANEJAR PARÁMETROS DE OPTIMIZACIÓN EN SIMULACIÓN
    # =========================
    def refresh_sim_params_combobox():
        """Actualiza el combobox con los proyectos de optimización disponibles"""
        # Limpiar valores actuales
        sim_params_cb['values'] = ()
        
        # Crear lista de proyectos de optimización
        opt_projects = []
        opt_mapping = {}
        
        for i, opt in enumerate(optimizations):
            project_id = opt.get('project_id', f'Proyecto_{i+1}')
            project_name = opt.get('project_name', f'Optimización {i+1}')
            params = opt.get('params_opt', {})
            
            # Crear texto descriptivo
            if params:
                display_text = f"{project_id} - {project_name} (p={params.get('p',0):.4f}, q={params.get('q',0):.4f}, α={params.get('alpha',0):.4f})"
            else:
                display_text = f"{project_id} - {project_name}"
            
            opt_projects.append(display_text)
            opt_mapping[display_text] = i
        
        # Actualizar combobox
        if opt_projects:
            sim_params_cb['values'] = tuple(opt_projects)
            sim_params_cb.opt_mapping = opt_mapping
            # Seleccionar el primer elemento si hay
            sim_params_cb.set(opt_projects[0])
        else:
            sim_params_cb['values'] = ("No hay proyectos de optimización",)
            sim_params_cb.set("No hay proyectos de optimización")
    
    def cargar_params_seleccionados(combo):
        """Carga los parámetros del proyecto de optimización seleccionado"""
        sel = combo.get()
        if not sel or sel == "No hay proyectos de optimización":
            messagebox.showwarning("Parámetros", "No hay proyecto de optimización seleccionado")
            return
        
        # Usar el mapeo para obtener el índice
        mapping = getattr(combo, "opt_mapping", {})
        idx = mapping.get(sel, None)
        
        if idx is None:
            messagebox.showwarning("Parámetros", "No se pudo cargar parámetros seleccionados")
            return
        
        if idx < 0 or idx >= len(optimizations):
            messagebox.showwarning("Parámetros", "Índice de proyecto inválido")
            return
        
        opt = optimizations[idx]
        params = opt.get("params_opt", {})
        
        # Cargar parámetros en el atributo del combobox
        combo.selected_params = {
            "p": params.get("p", 0.001),
            "q": params.get("q", 0.1),
            "alpha": params.get("alpha", 0.5),
            "beta": params.get("beta", 0.5)
        }
        
        messagebox.showinfo("Parámetros", 
                           f"Parámetros cargados del proyecto '{opt.get('project_name', 'N/A')}':\n"
                           f"p = {params.get('p', 0.0):.6f}\n"
                           f"q = {params.get('q', 0.0):.6f}\n"
                           f"α = {params.get('alpha', 0.0):.6f}\n"
                           f"β = {params.get('beta', 0.0):.6f}")



    def on_close():
        if messagebox.askyesno("Salir", "¿Desea guardar antes de salir?"):
            guardar_proyecto()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_close)

    notebook = ttk.Notebook(root)
    frame_nodos = ttk.Frame(notebook); frame_rel = ttk.Frame(notebook); frame_opt = ttk.Frame(notebook)
    notebook.add(frame_nodos, text="Nodos"); notebook.add(frame_rel, text="Relaciones"); notebook.add(frame_opt, text="Optimización")
    # ----------------- AÑADIMOS LA PESTAÑA SIMULACIÓN -----------------
    frame_sim = ttk.Frame(notebook)
    notebook.add(frame_sim, text="Simulación")
    notebook.pack(fill=tk.BOTH, expand=True)

       # ----------------- PESTAÑA NODOS -----------------
    cols_n = ("ID", "Nombre", "Vector semántico")  # QUITADA: "Categoria"
    tree_n = ttk.Treeview(frame_nodos, columns=cols_n, show="headings", height=15)
    for c in cols_n: tree_n.heading(c, text=c); tree_n.column(c, anchor="center")
    tree_n.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
    scroll_n = ttk.Scrollbar(frame_nodos, orient="vertical", command=tree_n.yview); tree_n.configure(yscrollcommand=scroll_n.set); scroll_n.pack(side=tk.LEFT, fill=tk.Y)
    frame_n_btn = ttk.Frame(frame_nodos); frame_n_btn.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=5)

    tooltip_nodo = ToolTip(tree_n, "")

    def actualizar_nodos():
        tree_n.delete(*tree_n.get_children())
        for k, v in nodes.items():
            # QUITADO: cat = v.get("categoria","")
            tree_n.insert("", tk.END, iid=k, values=(k, v['name'], "[" + " ".join(map(str, v['vector'].tolist())) + "]"))  # QUITADO: cat

    def nodo_seleccionado():
        sel = tree_n.selection(); return tree_n.item(sel[0])['values'][0] if sel else None

    def on_motion_nodos(event):
        row_id = tree_n.identify_row(event.y)
        if row_id and row_id in nodes:
            vector = nodes[row_id]["vector"]; tooltip_nodo.text = dimensiones_activas(vector); tooltip_nodo.show()
        else:
            tooltip_nodo.hide()

    tree_n.bind("<Motion>", on_motion_nodos); tree_n.bind("<Leave>", lambda e: tooltip_nodo.hide())

    ttk.Button(frame_n_btn, text="Agregar", command=lambda: ventana_nodo(actualizar_nodos)).pack(pady=5)

    # Editar solo un campo (ID/Nombre/Vector)  # QUITADO: Categoria
    def editar_campo_nodo():
        sel = nodo_seleccionado()
        if not sel:
            messagebox.showwarning("Aviso", "Seleccione un nodo")
            return
        nodo = sel
        w = tk.Toplevel(); w.title(f"Editar campo - Nodo {nodo}")
        tk.Label(w, text=f"Nodo: {nodo}", font=("Arial", 10, "bold")).grid(row=0, column=0, columnspan=2, pady=5)
        tk.Label(w, text="Campo:").grid(row=1, column=0, sticky="e")
        campo_var = tk.StringVar()
        campos = ["ID", "Nombre", "Vector"]  # QUITADO: "Categoria"
        cb = ttk.Combobox(w, values=campos, state="readonly", textvariable=campo_var)
        cb.grid(row=1, column=1, padx=5, pady=5)
        tk.Label(w, text="Valor actual:").grid(row=2, column=0, sticky="ne")
        current_txt = tk.Text(w, width=40, height=4); current_txt.grid(row=2, column=1, padx=5, pady=5)
        tk.Label(w, text="Nuevo valor:").grid(row=3, column=0, sticky="e")
        new_var = tk.StringVar(); new_entry = tk.Entry(w, textvariable=new_var, width=45); new_entry.grid(row=3, column=1, padx=5, pady=5)

        def on_campo_change(evt=None):
            campo = campo_var.get()
            if campo == "ID":
                current_txt.config(state="normal"); current_txt.delete("1.0", tk.END); current_txt.insert("1.0", nodo); current_txt.config(state="disabled")
                new_entry.delete(0, tk.END); new_entry.insert(0, nodo)
            elif campo == "Nombre":
                current_txt.config(state="normal"); current_txt.delete("1.0", tk.END); current_txt.insert("1.0", nodes[nodo]["name"]); current_txt.config(state="disabled")
                new_entry.delete(0, tk.END); new_entry.insert(0, nodes[nodo]["name"])
            # QUITADO: elif campo == "Categoria":
            #     current_txt.config(state="normal"); current_txt.delete("1.0", tk.END); current_txt.insert("1.0", nodes[nodo].get("categoria","")); current_txt.config(state="disabled")
            #     new_entry.delete(0, tk.END); new_entry.insert(0, nodes[nodo].get("categoria",""))
            elif campo == "Vector":
                current_txt.config(state="normal"); current_txt.delete("1.0", tk.END); current_txt.insert("1.0", " ".join(map(str, nodes[nodo]["vector"].tolist()))); current_txt.config(state="disabled")
                new_entry.delete(0, tk.END); new_entry.insert(0, " ".join(map(str, nodes[nodo]["vector"].tolist())))
        cb.bind("<<ComboboxSelected>>", on_campo_change)

        def guardar_campo():
            campo = campo_var.get(); nuevo = new_var.get().strip()
            if not campo:
                messagebox.showwarning("Aviso", "Seleccione un campo"); return
            if campo == "ID":
                new_id = nuevo
                if not new_id:
                    messagebox.showwarning("Aviso","ID no puede estar vacío"); return
                if new_id == nodo:
                    messagebox.showinfo("Info","No hubo cambio en el ID"); w.destroy(); return
                if new_id in nodes:
                    messagebox.showwarning("Aviso", "Ya existe un nodo con ese ID"); return
                nodes[new_id] = nodes.pop(nodo)
                # actualizar edges que referencian antiguo id
                for k, (i, j, c) in list(edges.items()):
                    ni, nj = i, j
                    if i == nodo: ni = new_id
                    if j == nodo: nj = new_id
                    edges[k] = (ni, nj, c)
                # invalidar stats
                edge_stats.clear()
                messagebox.showinfo("Éxito", f"ID cambiado: {nodo} -> {new_id}")
                actualizar_nodos(); actualizar_rel(); w.destroy(); return
            elif campo == "Nombre":
                if not nuevo: messagebox.showwarning("Aviso","Nombre no puede estar vacío"); return
                nodes[nodo]["name"] = nuevo; messagebox.showinfo("Éxito", "Nombre actualizado"); actualizar_nodos(); w.destroy(); return
            # QUITADO: elif campo == "Categoria":
            #     if not nuevo: messagebox.showwarning("Aviso","Categoría no puede estar vacía"); return
            #     if nuevo not in ADOPTER_CATEGORIES:
            #         if not messagebox.askyesno("Confirmar", "La categoría no está en la lista estándar. ¿Desea usarla igual?"):
            #             return
            #     nodes[nodo]["categoria"] = nuevo; messagebox.showinfo("Éxito", "Categoría actualizada"); actualizar_nodos(); w.destroy(); return
            elif campo == "Vector":
                if not nuevo: messagebox.showwarning("Aviso","Vector no puede estar vacío"); return
                try:
                    vec = np.array(list(map(float, nuevo.split())), dtype=float)
                    if len(vec) != 15: raise ValueError
                except:
                    messagebox.showwarning("Aviso","Vector semántico debe tener 15 números"); return
                nodes[nodo]["vector"] = vec; messagebox.showinfo("Éxito", "Vector actualizado"); actualizar_nodos(); w.destroy(); return

        tk.Button(w, text="Guardar campo", command=guardar_campo).grid(row=4, column=0, columnspan=2, pady=8)

    ttk.Button(frame_n_btn, text="Editar campo", command=editar_campo_nodo).pack(pady=5)

    # BORRAR NODO (limpia también relaciones y edge_stats)
    def borrar_nodo():
        nid = nodo_seleccionado()
        if not nid:
            messagebox.showwarning("Aviso","Seleccione un nodo")
            return
        if not messagebox.askyesno("Confirmar", f"¿Borrar nodo {nid} y sus relaciones asociadas?"):
            return
        nodes.pop(nid, None)
        # eliminar relaciones que referencian el nodo
        for k, (i, j, c) in list(edges.items()):
            if i == nid or j == nid:
                edges.pop(k, None)
                edge_stats.pop(k, None)
        edge_stats.clear()
        actualizar_nodos(); actualizar_rel()

    ttk.Button(frame_n_btn, text="Borrar", command=borrar_nodo).pack(pady=5)
    ttk.Button(frame_n_btn, text="Guardar Todo", command=guardar_proyecto).pack(pady=20)
    
    # =========================
    # NUEVO BOTÓN PARA DESCARGAR CSV DE NODOS
    # =========================
    ttk.Button(frame_n_btn, text="Descargar CSV (nodos)", 
               command=descargar_nodos_csv).pack(pady=10)
    
    actualizar_nodos()

    # ----------------- PESTAÑA RELACIONES -----------------
    cols_r = ("ID", "Nodo i", "Nodo j", "cij", "c~ij", "r_ij")
    tree_r = ttk.Treeview(frame_rel, columns=cols_r, show="headings", height=15)
    for c in cols_r: tree_r.heading(c, text=c); tree_r.column(c, anchor="center")
    tree_r.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
    scroll_r = ttk.Scrollbar(frame_rel, orient="vertical", command=tree_r.yview); tree_r.configure(yscrollcommand=scroll_r.set); scroll_r.pack(side=tk.LEFT, fill=tk.Y)
    frame_r_btn = ttk.Frame(frame_rel); frame_r_btn.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=5)

    def actualizar_rel(valores=None):
        tree_r.delete(*tree_r.get_children())
        if valores is None:
            if edge_stats:
                valores = {rid: (v["c_norm"], v["r"]) for rid, v in edge_stats.items()}
            else:
                valores = None
        for rid, (i, j, c) in edges.items():
            if valores and rid in valores:
                c_norm, r = valores[rid]; tree_r.insert("", tk.END, iid=rid, values=(rid, i, j, c, f"{c_norm:.4f}", f"{r:.4f}"))
            else:
                tree_r.insert("", tk.END, iid=rid, values=(rid, i, j, c, "", ""))

    def relacion_seleccionada():
        sel = tree_r.selection(); return tree_r.item(sel[0])['values'][0] if sel else None

    def btn_agregar_rel():
        if not nodes: messagebox.showwarning("Aviso", "Primero agregue nodos"); return
        ventana_relacion(actualizar_rel)

    ttk.Button(frame_r_btn, text="Agregar", command=btn_agregar_rel).pack(pady=5)

    # Editar campo de relación
    def editar_campo_relacion():
        rid = relacion_seleccionada()
        if not rid:
            messagebox.showwarning("Aviso", "Seleccione una relación"); return
        rel = rid
        w = tk.Toplevel(); w.title(f"Editar campo - Relación {rel}")
        tk.Label(w, text=f"Relación: {rel}", font=("Arial",10,"bold")).grid(row=0, column=0, columnspan=2, pady=5)
        tk.Label(w, text="Campo:").grid(row=1, column=0, sticky="e")
        campo_var = tk.StringVar(); campos = ["ID", "Nodo i", "Nodo j", "cij"]
        cb = ttk.Combobox(w, values=campos, state="readonly", textvariable=campo_var); cb.grid(row=1, column=1, padx=5, pady=5)
        tk.Label(w, text="Valor actual:").grid(row=2, column=0, sticky="ne")
        current_txt = tk.Text(w, width=40, height=3); current_txt.grid(row=2, column=1, padx=5, pady=5)
        tk.Label(w, text="Nuevo valor:").grid(row=3, column=0, sticky="e")
        new_var = tk.StringVar(); new_entry = tk.Entry(w, textvariable=new_var, width=45); new_entry.grid(row=3, column=1, padx=5, pady=5)

        def on_campo_change(evt=None):
            campo = campo_var.get()
            i,j,c = edges[rel]
            if campo == "ID":
                current_txt.config(state="normal"); current_txt.delete("1.0", tk.END); current_txt.insert("1.0", rel); current_txt.config(state="disabled")
                new_entry.delete(0, tk.END); new_entry.insert(0, rel)
            elif campo == "Nodo i":
                current_txt.config(state="normal"); current_txt.delete("1.0", tk.END); current_txt.insert("1.0", i); current_txt.config(state="disabled")
                new_entry.delete(0, tk.END); new_entry.insert(0, i)
            elif campo == "Nodo j":
                current_txt.config(state="normal"); current_txt.delete("1.0", tk.END); current_txt.insert("1.0", j); current_txt.config(state="disabled")
                new_entry.delete(0, tk.END); new_entry.insert(0, j)
            elif campo == "cij":
                current_txt.config(state="normal"); current_txt.delete("1.0", tk.END); current_txt.insert("1.0", str(c)); current_txt.config(state="disabled")
                new_entry.delete(0, tk.END); new_entry.insert(0, str(c))
        cb.bind("<<ComboboxSelected>>", on_campo_change)

        def guardar_campo():
            campo = campo_var.get(); nuevo = new_var.get().strip()
            if not campo:
                messagebox.showwarning("Aviso", "Seleccione un campo"); return
            i,j,c = edges[rel]
            if campo == "ID":
                new_id = nuevo
                if not new_id: messagebox.showwarning("Aviso","ID no puede estar vacío"); return
                if new_id == rel: messagebox.showinfo("Info","No hubo cambio en el ID"); w.destroy(); return
                if new_id in edges:
                    messagebox.showwarning("Aviso", "Ya existe una relación con ese ID"); return
                edges[new_id] = edges.pop(rel)
                if rel in edge_stats:
                    edge_stats[new_id] = edge_stats.pop(rel)
                messagebox.showinfo("Éxito", f"ID cambiado: {rel} -> {new_id}"); actualizar_rel(); w.destroy(); return
            elif campo == "Nodo i":
                if not nuevo: messagebox.showwarning("Aviso","Nodo i no puede estar vacío"); return
                if nuevo not in nodes:
                    messagebox.showwarning("Aviso", "Nodo seleccionado no existe"); return
                edges[rel] = (nuevo, j, c)
                edge_stats.pop(rel, None)
                messagebox.showinfo("Éxito", "Nodo i actualizado"); actualizar_rel(); w.destroy(); return
            elif campo == "Nodo j":
                if not nuevo: messagebox.showwarning("Aviso","Nodo j no puede estar vacío"); return
                if nuevo not in nodes:
                    messagebox.showwarning("Aviso", "Nodo seleccionado no existe"); return
                edges[rel] = (i, nuevo, c)
                edge_stats.pop(rel, None)
                messagebox.showinfo("Éxito", "Nodo j actualizado"); actualizar_rel(); w.destroy(); return
            elif campo == "cij":
                try:
                    cij = int(nuevo)
                except:
                    messagebox.showwarning("Aviso","cij debe ser un entero"); return
                edges[rel] = (i, j, cij)
                edge_stats.pop(rel, None)
                messagebox.showinfo("Éxito", "cij actualizado"); actualizar_rel(); w.destroy(); return

        tk.Button(w, text="Guardar campo", command=guardar_campo).grid(row=4, column=0, columnspan=2, pady=8)

    ttk.Button(frame_r_btn, text="Editar campo", command=editar_campo_relacion).pack(pady=5)
    ttk.Button(frame_r_btn, text="Borrar", command=lambda: (edges.pop(relacion_seleccionada(), None), edge_stats.pop(relacion_seleccionada(), None), actualizar_rel()) if relacion_seleccionada() else messagebox.showwarning("Aviso","Seleccione una relación")).pack(pady=5)

    ttk.Button(frame_r_btn, text="RED", command=lambda: abrir_ventana_grafo() if nodes else messagebox.showinfo("Info","No hay nodos")).pack(pady=10)
    ttk.Button(frame_r_btn, text="Matriz Numerica C", command=lambda: abrir_ventana_matriz("NumC")).pack(pady=5)
    ttk.Button(frame_r_btn, text="Matriz numerica R", command=lambda: abrir_ventana_matriz("NumR")).pack(pady=5)
    ttk.Button(frame_r_btn, text="Topología de la Red", command=mostrar_topologia).pack(pady=15)
    ttk.Button(frame_r_btn, text="Guardar Todo", command=guardar_proyecto).pack(pady=20)
    
    # =========================
    # NUEVO BOTÓN PARA DESCARGAR CSV DE RELACIONES
    # =========================
    ttk.Button(frame_r_btn, text="Descargar CSV (relaciones)", 
               command=descargar_relaciones_csv).pack(pady=10)

    def btn_actualizar_real():
        if not edges:
            messagebox.showinfo("Info", "No hay relaciones para calcular"); return
        compute_edge_stats()
        resultados = {rid: (v['c_norm'], v['r']) for rid, v in edge_stats.items()}
        actualizar_rel(resultados)
        messagebox.showinfo("Actualizar", "Valores c_norm y r calculados y mostrados en la tabla de relaciones.")

    ttk.Button(frame_r_btn, text="Actualizar", command=btn_actualizar_real).pack(pady=5)
    actualizar_rel()

    # =========================
    # PESTAÑA OPTIMIZACION
    # =========================
    container = ttk.Frame(frame_opt)
    container.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
    container.grid_columnconfigure(0, weight=0, minsize=460)
    container.grid_columnconfigure(1, weight=1)

    frm_left = ttk.Frame(container)
    frm_left.grid(row=0, column=0, sticky="n", padx=(0,10))

    ttk.Label(frm_left, text="Optimización de parámetros - Red Estática Global", font=("Arial", 12, "bold")).pack(pady=5)
    ttk.Label(frm_left, text="ID del proyecto:").pack(anchor="w", padx=5)
    entry_proj_id = ttk.Entry(frm_left, width=44); entry_proj_id.pack(padx=5, pady=3)
    ttk.Label(frm_left, text="Nombre del proyecto:").pack(anchor="w", padx=5)
    entry_proj = ttk.Entry(frm_left, width=44); entry_proj.pack(padx=5, pady=3)

    ttk.Label(frm_left, text="Serie t (eje x) - separar por comas o espacios:").pack(anchor="w", padx=5, pady=(8,0))
    txt_t = tk.Text(frm_left, height=3, width=52); txt_t.pack(padx=5, pady=3)

    ttk.Label(frm_left, text="Serie Fi (valores crudos, eje y) - separar por comas o espacios:").pack(anchor="w", padx=5, pady=(8,0))
    txt_fi = tk.Text(frm_left, height=3, width=52); txt_fi.pack(padx=5, pady=3)

    ttk.Label(frm_left, text="Relaciones por paso temporal (una línea por t; IDs separados por comas o espacios):").pack(anchor="w", padx=5, pady=(8,0))
    txt_weekly_rel = tk.Text(frm_left, height=4, width=52)
    txt_weekly_rel.pack(padx=5, pady=3)
    ttk.Label(frm_left, text="Ejemplo:\nrel1 rel2\nrel3\n\n(Primera línea = relaciones activadas en t0, ...)", font=("Arial", 8)).pack(anchor="w", padx=5, pady=(0,6))

    ttk.Button(frm_left, text="Cargar CSV (t,Fi)", command=lambda: cargar_csv_series(txt_t, txt_fi)).pack(pady=5)

    params_frame = ttk.Frame(frm_left)
    params_frame.pack(fill=tk.X, padx=5, pady=4)
    ttk.Label(params_frame, text="Escala de tiempo:").grid(row=0, column=0, sticky="w")
    combo_scale = ttk.Combobox(params_frame, values=["días","semanas","mesas","años"], state="readonly", width=12); combo_scale.grid(row=0, column=1, padx=6, sticky="w"); combo_scale.set("mesas")
    ttk.Label(params_frame, text="Regularización λ:").grid(row=1, column=0, sticky="w", pady=(6,0))
    entry_lambda = ttk.Entry(params_frame, width=14); entry_lambda.grid(row=1, column=1, sticky="w", padx=6, pady=(6,0)); entry_lambda.insert(0,str(1e-6))
    ttk.Label(params_frame, text="Max iter:").grid(row=2, column=0, sticky="w", pady=(6,0))
    entry_maxiter = ttk.Entry(params_frame, width=14); entry_maxiter.grid(row=2, column=1, sticky="w", padx=6, pady=(6,0)); entry_maxiter.insert(0,"500")
    ttk.Label(params_frame, text="Peso para error final (w_T):").grid(row=3, column=0, sticky="w", pady=(6,0))
    entry_final_weight = ttk.Entry(params_frame, width=14); entry_final_weight.grid(row=3, column=1, sticky="w", padx=6, pady=(6,0)); entry_final_weight.insert(0,"5")

    action_frame = ttk.Frame(frm_left)
    action_frame.pack(fill=tk.X, padx=5, pady=10)
    ttk.Button(action_frame, text="Ejecutar optimización (robusta)", command=lambda: ejecutar_optimizacion(entry_proj_id, entry_proj, txt_t, txt_fi, combo_scale, txt_weekly_rel, entry_lambda, entry_maxiter, entry_final_weight)).pack(side=tk.LEFT, padx=(0,6))
    # Conservamos la llamada simple a consulta_opt() ahora que está definida en este scope
    ttk.Button(action_frame, text="Consulta", command=lambda: consulta_opt()).pack(side=tk.LEFT, padx=(0,6))

    def btn_mostrar_subred():
        weekly_input_text = txt_weekly_rel.get("1.0", tk.END)
        weekly_relations = parse_weekly_relations(weekly_input_text)
        if not weekly_relations:
            if not messagebox.askyesno("Subred", "No se han ingresado relaciones por paso temporal. ¿Desea mostrar la red completa sin subgrafo resaltado?"):
                return
        abrir_ventana_subgrafo_corregida(weekly_relations)  # CORREGIDO: Nueva función
    ttk.Button(action_frame, text="Subred", command=btn_mostrar_subred).pack(side=tk.LEFT)

    # ------------------------------ panel derecho ------------------------------
    frm_right_container = ttk.Frame(container)
    frm_right_container.grid(row=0, column=1, sticky="nsew")
    canvas = tk.Canvas(frm_right_container, borderwidth=0, highlightthickness=0)
    vscroll = ttk.Scrollbar(frm_right_container, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=vscroll.set)
    vscroll.pack(side=tk.RIGHT, fill=tk.Y)
    canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    inner_frame = ttk.Frame(canvas)
    inner_window = canvas.create_window((0,0), window=inner_frame, anchor='nw')
    def _on_frame_configure(event):
        canvas.configure(scrollregion=canvas.bbox("all"))
    inner_frame.bind("<Configure>", _on_frame_configure)
    def _on_canvas_configure(event):
        canvas.itemconfigure(inner_window, width=event.width)
    canvas.bind("<Configure>", _on_canvas_configure)

    ttk.Label(inner_frame, text="Configuración y observaciones - Modelo de Red Estática", font=("Arial", 11, "bold")).pack(anchor="nw", pady=(6,4), padx=6)
    help_txt = (
        "MODELO ESTÁTICO GLOBAL:\n"
        "- La red es estática: los valores de c_ij normalizado y r_ij NO varían con el tiempo.\n"
        "- Para la optimización se usan los valores calculados en la pestaña de Relaciones (edge_stats).\n"
        "- Los datos (t, Fi) representan la adopción GLOBAL de toda la red (no por categoría).\n\n"
        "Relaciones por paso temporal:\n"
        "- Ingrese IDs de relaciones por línea para cada paso (acumulativas).\n\n"
        "Inicial y final:\n"
        "- Se inicializa la simulación con el valor observado en t0.\n"
        "- Use 'Peso para error final (w_T)' para penalizar la diferencia en el último paso (ya no afecta la función objetivo).\n\n"
        "Normalización: min-max.\n"
    )
    txt_help = tk.Text(inner_frame, height=14, wrap="word")
    txt_help.insert("1.0", help_txt); txt_help.config(state="disabled")
    txt_help.pack(fill=tk.BOTH, expand=False, padx=6, pady=6)

    obs_frame = ttk.Frame(inner_frame)
    obs_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
    txt_observ = tk.Text(obs_frame, wrap="word")
    h_scrollbar = ttk.Scrollbar(obs_frame, orient="horizontal", command=txt_observ.xview)
    v_scrollbar = ttk.Scrollbar(obs_frame, orient="vertical", command=txt_observ.yview)
    txt_observ.configure(xscrollcommand=h_scrollbar.set, yscrollcommand=v_scrollbar.set)
    h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
    v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    txt_observ.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    help_btns_frame = ttk.Frame(inner_frame)
    help_btns_frame.pack(fill=tk.X, padx=6, pady=(6,12))
    ttk.Button(help_btns_frame, text="Ayuda rápida", command=lambda: messagebox.showinfo("Ayuda", "Ingrese series t y Fi; si desea limitar la simulación a un subgrafo, ingrese relaciones por paso temporal; luego ejecute la optimización.")).pack(side=tk.LEFT)
    ttk.Button(help_btns_frame, text="Ver topología / nodos", command=lambda: mostrar_topologia() if edges else messagebox.showinfo("Info","No hay relaciones")).pack(side=tk.LEFT, padx=6)

    # ---------------------------------------------------------
    # consulta_opt definida DENTRO de main_app para acceso a widgets
    # ---------------------------------------------------------
    def consulta_opt():
        w = tk.Toplevel(); w.title("Consulta de optimizaciones"); w.geometry("900x600")
        list_frame = ttk.Frame(w)
        list_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        listbox = tk.Listbox(list_frame, width=100, height=15)
        list_scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=listbox.yview)
        listbox.configure(yscrollcommand=list_scrollbar.set)
        list_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        def refresh_listbox():
            listbox.delete(0, tk.END)
            for i,opt in enumerate(optimizations):
                pid = opt.get("project_id",""); name = opt.get("project_name","")
                listbox.insert(tk.END, f"{i+1}. [{pid}] {name}")
        refresh_listbox()

        detail_frame = ttk.Frame(w); detail_frame.pack(padx=10, pady=5, fill=tk.BOTH, expand=True)
        detail_txt = tk.Text(detail_frame, height=10, wrap="none")
        h_scrollbar = ttk.Scrollbar(detail_frame, orient="horizontal", command=detail_txt.xview)
        v_scrollbar = ttk.Scrollbar(detail_frame, orient="vertical", command=detail_txt.yview)
        detail_txt.configure(xscrollcommand=h_scrollbar.set, yscrollcommand=v_scrollbar.set)
        h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X); v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y); detail_txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        def show_detail(evt=None):
            sel = listbox.curselection()
            if not sel:
                detail_txt.config(state="normal"); detail_txt.delete("1.0", tk.END); detail_txt.config(state="disabled"); return
            idx = sel[0]; opt = optimizations[idx]
            metrics = opt.get("metrics", {})
            r2 = metrics.get("R2_norm", float('nan'))
            rmse = metrics.get("RMSE_norm", float('nan'))
            params = opt.get("params_opt", {})
            info_text = (
                f"PROYECTO: {opt.get('project_name', '')} (ID: {opt.get('project_id', '')})\n"
                f"Escala de tiempo: {opt.get('timescale', '')}\n"
                f"Nodos: {opt.get('network_stats', {}).get('num_nodes', 'N/A')}, "
                f"Relaciones: {opt.get('network_stats', {}).get('num_edges', 'N/A')}\n\n"
                f"PARÁMETROS ÓPTIMOS:\n"
                f"p = {params.get('p', 0):.6f}\n"
                f"q = {params.get('q', 0):.6f}\n"
                f"α = {params.get('alpha', 0):.6f}\n"
                f"β = {params.get('beta', 0):.6f}\n"
                f"γ = {params.get('gamma', 0):.6f}\n\n"
                f"MÉTRICAS DE AJUSTE (normalizadas):\n"
                f"R² = {r2:.6f}\n"
                f"RMSE = {rmse:.6f}\n\n"
                f"MÉTRICAS DE AJUSTE (datos originales):\n"
                f"RMSE = {metrics.get('RMSE_original', float('nan')):.6f}\n\n"
                f"NORMALIZACIÓN:\n"
                f"Fmin = {opt.get('Fmin', 0)}\n"
                f"Fmax = {opt.get('Fmax', 0)}\n"
            )
            detail_txt.config(state="normal"); detail_txt.delete("1.0", tk.END)
            detail_txt.insert("1.0", info_text); detail_txt.config(state="disabled")

        listbox.bind("<<ListboxSelect>>", show_detail)

        def save_fig_as_jpeg(fig, opt_rec):
            path = filedialog.asksaveasfilename(defaultextension=".jpg", filetypes=[("JPEG files","*.jpg")], initialfile=f"opt_{opt_rec.get('project_id','opt')}.jpg")
            if path:
                fig.savefig(path, dpi=300)
                messagebox.showinfo("Guardar", f"Gráfica guardada en {path}")

        def mostrar_grafica_seleccionada():
            sel = listbox.curselection()
            if not sel: messagebox.showwarning("Aviso", "Seleccione una optimización"); return
            idx = sel[0]; opt = optimizations[idx]
            win = tk.Toplevel(); win.title(f"Resultados Optimización — {opt.get('project_name','')}")
            fig, ax = plt.subplots(figsize=(9,5))
            t = opt["t"]; fi_norm_local = np.array(opt["fi_obs_normalized"]); mean_curve_local = np.array(opt["mean_curve_opt"])
            ax.plot(t, fi_norm_local, marker='o', linestyle='-', label='Observado (Fi) normalizado')
            ax.plot(t, mean_curve_local, marker='s', linestyle='--', label='Optimizado (sim.)')
            ax.set_xlabel(f"Tiempo ({opt.get('timescale','')})", fontsize=12)
            ax.set_ylabel("Adopción (normalizada)", fontsize=12)
            ax.set_title(f"Proyecto: {opt.get('project_name','')} - Modelo de Red Estática Global", fontsize=14)
            ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
            graph_frame = ttk.Frame(win); graph_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
            canvas_fig = FigureCanvasTkAgg(fig, master=graph_frame); canvas_fig.get_tk_widget().pack(fill=tk.BOTH, expand=True)

            metrics_frame = ttk.Frame(win); metrics_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
            ttk.Label(metrics_frame, text="Parámetros optimizados y métricas:", font=("Arial", 10, "bold")).pack(anchor='w', padx=5)
            text_container = ttk.Frame(metrics_frame); text_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
            params_txt = tk.Text(text_container, height=12, wrap="none")
            h_scrollbar = ttk.Scrollbar(text_container, orient="horizontal", command=params_txt.xview)
            v_scrollbar = ttk.Scrollbar(text_container, orient="vertical", command=params_txt.yview)
            params_txt.configure(xscrollcommand=h_scrollbar.set, yscrollcommand=v_scrollbar.set)
            h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X); v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y); params_txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

            metrics = opt.get("metrics", {})
            r2 = metrics.get("R2_norm", float('nan')); rmse = metrics.get("RMSE_norm", float('nan'))
            params_txt.insert("1.0", "PARÁMETROS OPTIMIZADOS:\n")
            params_txt.insert(tk.END, json.dumps(opt["params_opt"], indent=4))
            params_txt.insert(tk.END, "\n\nMÉTRICAS DE AJUSTE (normalizadas):\n")
            params_txt.insert(tk.END, f"R² = {r2:.6f}\n")
            params_txt.insert(tk.END, f"RMSE = {rmse:.6f}\n")
            params_txt.config(state="disabled")

            def guardar_opt_local():
                path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON files","*.json")], initialfile=f"opt_{opt.get('project_id','opt')}.json")
                if path:
                    with open(path, "w", encoding="utf8") as f: json.dump(opt, f, indent=4, ensure_ascii=False)
                    messagebox.showinfo("Guardar", f"Optimización guardada en {path}")

            btn_frame = ttk.Frame(win); btn_frame.pack(fill=tk.X, pady=5, padx=10)
            ttk.Button(btn_frame, text="Guardar optimización (JSON)", command=guardar_opt_local).pack(side=tk.LEFT, padx=5)
            ttk.Button(btn_frame, text="Guardar gráfica (JPEG)", command=lambda: save_fig_as_jpeg(fig, opt)).pack(side=tk.LEFT, padx=5)
            ttk.Button(btn_frame, text="Cerrar", command=win.destroy).pack(side=tk.RIGHT, padx=5)
            canvas_fig.draw()

        def editar_seleccionada():
            sel = listbox.curselection()
            if not sel: messagebox.showwarning("Aviso", "Seleccione una optimización"); return
            idx = sel[0]; opt = optimizations[idx]
            # cargar datos en los widgets de la pestaña Optimización
            entry_proj_id.delete(0, tk.END); entry_proj_id.insert(0, opt.get("project_id",""))
            entry_proj.delete(0, tk.END); entry_proj.insert(0, opt.get("project_name",""))
            combo_scale.set(opt.get("timescale", "mesas"))
            tvals = opt.get("t", []); fi_raw = opt.get("fi_raw", [])
            txt_t.delete("1.0", tk.END); txt_t.insert("1.0", " ".join(map(str,tvals)))
            txt_fi.delete("1.0", tk.END); txt_fi.insert("1.0", " ".join(map(str,fi_raw)))
            # Cargar weekly_relations si existen
            wr = opt.get("weekly_relations", [])
            txt_weekly_rel.delete("1.0", tk.END)
            if wr:
                for week in wr:
                    txt_weekly_rel.insert(tk.END, " ".join(map(str, week)) + "\n")
            # Cargar final weight si existe
            fw = opt.get("final_weight", None)
            if fw is not None:
                entry_final_weight.delete(0, tk.END); entry_final_weight.insert(0, str(fw))
            messagebox.showinfo("Editar", "Datos cargados en la pestaña Optimización. Revise y ejecute si lo desea.")
            w.destroy()

        def borrar_seleccionada():
            sel = listbox.curselection()
            if not sel: messagebox.showwarning("Aviso", "Seleccione una optimización"); return
            idx = sel[0]; opt = optimizations[idx]
            if not messagebox.askyesno("Confirmar", f"¿Eliminar la optimización '{opt.get('project_name','')}' (ID {opt.get('project_id','')})?"): return
            optimizations.pop(idx); refresh_listbox(); detail_txt.config(state="normal"); detail_txt.delete("1.0", tk.END); detail_txt.config(state="disabled"); messagebox.showinfo("Eliminado", "Optimización eliminada de la memoria de la aplicación.")

        def export_selected():
            sel = listbox.curselection()
            if not sel: messagebox.showwarning("Aviso", "Seleccione una optimización para exportar"); return
            opt = optimizations[sel[0]]; path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON files","*.json")], initialfile=f"opt_{opt.get('project_id','opt')}.json")
            if path:
                with open(path, "w", encoding="utf8") as f: json.dump(opt, f, indent=4, ensure_ascii=False)
                messagebox.showinfo("Exportar", f"Optimización exportada a {path}")

        btns_frame = ttk.Frame(w); btns_frame.pack(fill=tk.X, pady=5, padx=10)
        ttk.Button(btns_frame, text="Mostrar gráfica y métricas", command=mostrar_grafica_seleccionada).pack(side=tk.LEFT, padx=5)
        ttk.Button(btns_frame, text="Editar seleccionada", command=editar_seleccionada).pack(side=tk.LEFT, padx=5)
        ttk.Button(btns_frame, text="Borrar seleccionada", command=borrar_seleccionada).pack(side=tk.LEFT, padx=5)
        ttk.Button(btns_frame, text="Exportar seleccionada", command=export_selected).pack(side=tk.LEFT, padx=5)
        ttk.Button(btns_frame, text="Cerrar", command=w.destroy).pack(side=tk.RIGHT, padx=5)

    # =========================
    # ----------------- PESTAÑA SIMULACIÓN (UI y callbacks) -----------------
    # =========================
    # estructura: panel izquierdo (inputs) + panel derecho (ayuda / resultados)
    sim_container = ttk.Frame(frame_sim)
    sim_container.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
    sim_container.grid_columnconfigure(0, weight=0, minsize=480)
    sim_container.grid_columnconfigure(1, weight=1)

    frm_sim_left = ttk.Frame(sim_container)
    frm_sim_left.grid(row=0, column=0, sticky="n", padx=(0,10))

    ttk.Label(frm_sim_left, text="Simulación de difusión - Proyección de proyectos futuros", font=("Arial", 12, "bold")).pack(pady=6)
    ttk.Label(frm_sim_left, text="ID del proyecto:").pack(anchor="w", padx=5)
    entry_sim_id = ttk.Entry(frm_sim_left, width=48); entry_sim_id.pack(padx=5, pady=3)
    ttk.Label(frm_sim_left, text="Nombre del proyecto:").pack(anchor="w", padx=5)
    entry_sim_name = ttk.Entry(frm_sim_left, width=48); entry_sim_name.pack(padx=5, pady=3)

    # Dimensiones semánticas (checkbuttons en frame scrollable)
    ttk.Label(frm_sim_left, text="Áreas de acción / Dimensiones (seleccione varias):").pack(anchor="w", padx=5, pady=(8,0))
    dims_frame = ttk.Frame(frm_sim_left, relief="groove", borderwidth=1)
    dims_frame.pack(fill=tk.BOTH, padx=5, pady=5)
    dims_canvas = tk.Canvas(dims_frame, height=160)
    dims_scroll = ttk.Scrollbar(dims_frame, orient="vertical", command=dims_canvas.yview)
    dims_inner = ttk.Frame(dims_canvas)
    dims_inner.bind("<Configure>", lambda e: dims_canvas.configure(scrollregion=dims_canvas.bbox("all")))
    dims_canvas.create_window((0,0), window=dims_inner, anchor='nw')
    dims_canvas.configure(yscrollcommand=dims_scroll.set)
    dims_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    dims_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    # checkbuttons
    dim_vars = []
    for i in range(1,16):
        var = tk.IntVar()
        cb = ttk.Checkbutton(dims_inner, text=f"{i}. {DIMENSIONES_VECTOR[i]}", variable=var)
        cb.pack(anchor="w", padx=4, pady=1)
        dim_vars.append(var)

    # Núcleo: número y selección
    ttk.Label(frm_sim_left, text="Núcleo de difusión - número de nodos:").pack(anchor="w", padx=5, pady=(8,0))
    spin_core_n = tk.Spinbox(frm_sim_left, from_=0, to=max(0, len(nodes)), width=6)
    spin_core_n.pack(anchor="w", padx=5, pady=3)
    ttk.Button(frm_sim_left, text="Seleccionar nodos del núcleo", command=lambda: seleccionar_nodos_nucleo(spin_core_n, entry_sim_name)).pack(padx=5, pady=4)

    # Mercado potencial (nueva entrada)
    ttk.Label(frm_sim_left, text="Mercado Potencial (% de nodos susceptibles):").pack(anchor="w", padx=5, pady=(8,0))
    entry_mercado = tk.Spinbox(frm_sim_left, from_=0, to=100, width=6)
    entry_mercado.pack(anchor="w", padx=5, pady=3)
    entry_mercado.delete(0, tk.END)
    entry_mercado.insert(0, "100")

    # escala y duración
    ttk.Label(frm_sim_left, text="Escala de tiempo:").pack(anchor="w", padx=5, pady=(8,0))
    combo_sim_scale = ttk.Combobox(frm_sim_left, values=["días","semanas","mesas","años"], state="readonly", width=12)
    combo_sim_scale.set("mesas"); combo_sim_scale.pack(anchor="w", padx=5, pady=3)
    ttk.Label(frm_sim_left, text="Duración (n unidades):").pack(anchor="w", padx=5, pady=(6,0))
    entry_sim_duration = tk.Spinbox(frm_sim_left, from_=1, to=1000, width=8); entry_sim_duration.pack(anchor="w", padx=5, pady=3)

    # Selección de parámetros optimizados
        # Selección de parámetros optimizados
    ttk.Label(frm_sim_left, text="Parámetros optimizados (seleccione uno):").pack(anchor="w", padx=5, pady=(8,0))
    sim_params_cb = ttk.Combobox(frm_sim_left, values=[], state="readonly", width=48)
    sim_params_cb.pack(anchor="w", padx=5, pady=3)
    
    # Inicializar el combobox con valores vacíos
    sim_params_cb['values'] = ("No hay proyectos de optimización",)
    sim_params_cb.set("No hay proyectos de optimización")
    
    ttk.Button(frm_sim_left, text="Cargar parámetros seleccionados", 
              command=lambda: cargar_params_seleccionados(sim_params_cb)).pack(anchor="w", padx=5, pady=(2,6))
    ttk.Button(frm_sim_left, text="Actualizar lista", 
              command=lambda: refresh_sim_params_combobox()).pack(anchor="w", padx=5, pady=(0,10))
    # Botones de acción
    ttk.Button(frm_sim_left, text="Ejecutar simulación", command=lambda: ejecutar_simulation_from_ui(entry_sim_id, entry_sim_name, dim_vars, spin_core_n, entry_mercado, combo_sim_scale, entry_sim_duration, sim_params_cb)).pack(padx=5, pady=(10,4))
    ttk.Button(frm_sim_left, text="Consulta simulaciones", command=lambda: consulta_sim()).pack(padx=5, pady=(2,10))

    # Right panel: ayuda y resultados
    frm_sim_right = ttk.Frame(sim_container)
    frm_sim_right.grid(row=0, column=1, sticky="nsew")
    sim_help = (
        "Simulación proyectiva:\n"
        "- Seleccione dimensiones semánticas que definan rutas preferenciales de difusión.\n"
        "- Defina el número y nodos del núcleo de difusión.\n"
        "- Mercado Potencial: porcentaje de nodos susceptibles de adoptar (0-100%).\n"
        "  Los valores de Fi representan fracciones de este mercado potencial.\n"
        "- Seleccione un set de parámetros optimizados (p,q,α,β) previamente calculado.\n"
        "- La simulación usará c_ij normalizado y r_ij de la pestaña Relaciones.\n"
        "- Resultados: gráfica de difusión, tabla t vs Fi, subgrafo final (nodos activados), y lista de activaciones por paso.\n"
    )
    txt_sim_help = tk.Text(frm_sim_right, height=10, wrap="word")
    txt_sim_help.insert("1.0", sim_help); txt_sim_help.config(state="disabled")
    txt_sim_help.pack(fill=tk.BOTH, padx=6, pady=6)

    # panel resultados con botones (cada uno abre ventana emergente)
    res_buttons = ttk.Frame(frm_sim_right)
    res_buttons.pack(fill=tk.X, padx=6, pady=6)
    ttk.Button(res_buttons, text="Mostrar gráfica de difusión (última)", command=lambda: mostrar_ultima_sim_graph()).pack(side=tk.LEFT, padx=4)
    ttk.Button(res_buttons, text="Mostrar tabla t vs Fi (última)", command=lambda: mostrar_ultima_sim_table()).pack(side=tk.LEFT, padx=4)
    ttk.Button(res_buttons, text="Mostrar subgrafo final (última)", command=lambda: mostrar_ultima_sim_subgrafo_corregido()).pack(side=tk.LEFT, padx=4)  # CORREGIDO
    ttk.Button(res_buttons, text="Mostrar activaciones por paso (última)", command=lambda: mostrar_ultima_sim_activations()).pack(side=tk.LEFT, padx=4)

    # funciones relacionadas a la UI interna de la pestaña
    def seleccionar_nodos_nucleo(spin_widget, name_entry):
        try:
            required = int(spin_widget.get())
        except:
            required = 0
        if required <= 0:
            messagebox.showinfo("Núcleo", "Número de nodos del núcleo es 0 — no se seleccionarán nodos.")
            return
        # ventana de selección con multiselección
        w = tk.Toplevel(); w.title("Seleccionar nodos del núcleo"); w.geometry("400x400")
        lb = tk.Listbox(w, selectmode='multiple', height=18)
        for nid, info in nodes.items():
            lb.insert(tk.END, f"{nid} - {info['name']}")
        lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6, pady=6)
        vs = ttk.Scrollbar(w, orient="vertical", command=lb.yview); lb.config(yscrollcommand=vs.set); vs.pack(side=tk.LEFT, fill=tk.Y)
        def confirmar():
            sel = lb.curselection()
            if len(sel) != required:
                if not messagebox.askyesno("Confirmar selección", f"Ha seleccionado {len(sel)} nodos; se esperaba {required}. ¿Desea continuar con esta selección?"):
                    return
            # guardar selección temporal en una variable de la UI (atributo en entry para recuperar)
            chosen = [lb.get(i).split(" - ")[0] for i in sel]
            entry_sim_name.chosen_core_nodes = chosen
            messagebox.showinfo("Seleccionados", f"{len(chosen)} nodos seleccionados como núcleo.")
            w.destroy()
        ttk.Button(w, text="Confirmar selección", command=confirmar).pack(pady=6)

    def cargar_params_seleccionados(combo):
        sel = combo.get()
        if not sel:
            messagebox.showwarning("Parámetros", "No hay conjunto seleccionado")
            return
        # extraer índice de optimizations según display: guardamos mapping
        mapping = getattr(sim_params_cb, "opt_mapping", {})
        idx = mapping.get(sel, None)
        if idx is None:
            messagebox.showwarning("Parámetros", "No se pudo cargar parámetros seleccionados")
            return
        opt = optimizations[idx]
        params = opt.get("params_opt", {})
        # insertar en un atributo para que al ejecutar sim use esos params
        sim_params_cb.selected_params = {"p": params.get("p",0.001), "q": params.get("q",0.1), "alpha": params.get("alpha",0.5), "beta": params.get("beta",0.5)}
        messagebox.showinfo("Parámetros", f"Parámetros cargados: p={params.get('p',0.0):.6f}, q={params.get('q',0.0):.6f}, α={params.get('alpha',0.0):.6f}")

    def ejecutar_simulation_from_ui(entry_id, entry_name, dim_vars, spin_core, entry_mercado, combo_scale, entry_duration, combo_params):
        sim_id = entry_id.get().strip()
        if not sim_id:
            messagebox.showwarning("Simulación", "Ingrese ID del proyecto (simulación)."); return
        sim_name = entry_name.get().strip()
        if not sim_name:
            messagebox.showwarning("Simulación", "Ingrese nombre del proyecto."); return
        # dimensiones seleccionadas
        selected_dims = [i+1 for i,var in enumerate(dim_vars) if var.get()==1]
        # núcleos seleccionados guardados en entry_sim_name.chosen_core_nodes por la UX
        core_nodes = getattr(entry_name, "chosen_core_nodes", [])
        try:
            required = int(spin_core.get())
        except:
            required = 0
        if required>0 and not core_nodes:
            if not messagebox.askyesno("Núcleo", "No ha seleccionado nodos del núcleo. ¿Desea continuar sin núcleo?"):
                return
        # mercado potencial
        try:
            mercado_porcentaje = float(entry_mercado.get())
            if mercado_porcentaje < 0 or mercado_porcentaje > 100:
                messagebox.showwarning("Mercado Potencial", "El porcentaje debe estar entre 0 y 100.")
                return
            mercado_frac = mercado_porcentaje / 100.0
        except:
            messagebox.showwarning("Simulación", "Mercado potencial inválido."); return
        # duration
        try:
            duration = int(entry_duration.get())
        except:
            messagebox.showwarning("Simulación", "Duración inválida."); return
        scale = combo_scale.get()
                # Verificar que los parámetros se hayan cargado
        if not hasattr(sim_params_cb, "selected_params"):
            messagebox.showwarning("Parámetros", "Primero debe cargar parámetros desde un proyecto de optimización")
            return
        # params
        params = getattr(sim_params_cb, "selected_params", None)
        if params is None:
            # intentar tomar primer conjunto de optimizations si existe
            if optimizations:
                ps = optimizations[-1].get("params_opt", {})
                params = {"p": ps.get("p",0.001), "q": ps.get("q",0.1), "alpha": ps.get("alpha",0.5), "beta": ps.get("beta",0.5)}
            else:
                params = {"p": 0.001, "q": 0.1, "alpha": 0.5, "beta": 0.5}
        # affinity_threshold & expand: por ahora valores por defecto
        sim_rec = run_simulation_and_store(sim_id, sim_name, selected_dims, core_nodes, scale, duration, params, mercado_potencial_frac=mercado_frac, affinity_threshold=0.0, expand=False)
        if sim_rec is None:
            return
        messagebox.showinfo("Simulación", f"Simulación ejecutada y almacenada (ID interna: {sim_rec.get('timestamp')}). Puede consultarla con 'Consulta simulaciones' o usar botones de la derecha para visualizar la última simulación.")
        # refrescar combobox de parámetros si es necesario (para mapping de optimizations)
        refresh_sim_params_combobox()

    # helpers para visualizar la última simulación almacenada
    def get_last_sim():
        return simulations[-1] if simulations else None

    def mostrar_ultima_sim_graph():
        sim = get_last_sim()
        if not sim:
            messagebox.showinfo("Simulación", "No hay simulaciones almacenadas.") ; return
        fig, ax = plt.subplots(figsize=(8,4))
        t = list(range(1, sim['duration']+1))
        mean_curve = np.array(sim['mean_curve'])
        mercado_frac = sim.get('mercado_potencial_frac', 1.0)
        total_nodos = len(sim.get('population_nodes', []))
        mercado_nodos = len(sim.get('mercado_potencial_nodes', []))
        
        ax.plot(t, mean_curve, marker='s', linestyle='--', label=f'Simulación (media, mercado potencial={mercado_frac*100:.1f}%)')
        ax.set_xlabel(f"Tiempo ({sim.get('scale','')})"); ax.set_ylabel("Adopción (fracción del mercado potencial)")
        ax.set_title(f"{sim.get('sim_name','')} — Simulación\nTotal nodos: {total_nodos}, Mercado potencial: {mercado_nodos}"); ax.grid(True); ax.legend()
        win = tk.Toplevel(); win.title("Gráfica de difusión (simulación)")
        frame = ttk.Frame(win); frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        canvas_fig = FigureCanvasTkAgg(fig, master=frame); canvas_fig.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        def save_fig():
            path = filedialog.asksaveasfilename(defaultextension=".jpg", filetypes=[("JPEG files","*.jpg")], initialfile=f"sim_{sim.get('sim_id','sim')}.jpg")
            if path:
                fig.savefig(path, dpi=300); messagebox.showinfo("Guardar", f"Gráfica guardada en {path}")
        ttk.Button(win, text="Guardar gráfica (JPEG)", command=save_fig).pack(pady=6)
        canvas_fig.draw()

    def mostrar_ultima_sim_table():
        sim = get_last_sim()
        if not sim:
            messagebox.showinfo("Simulación", "No hay simulaciones almacenadas.") ; return
        win = tk.Toplevel(); win.title("Tabla t vs Fi (simulación)")
        text = tk.Text(win, wrap="none", height=20)
        hsb = ttk.Scrollbar(win, orient="horizontal", command=text.xview); vsb = ttk.Scrollbar(win, orient="vertical", command=text.yview)
        text.configure(xscrollcommand=hsb.set, yscrollcommand=vsb.set)
        hsb.pack(side=tk.BOTTOM, fill=tk.X); vsb.pack(side=tk.RIGHT, fill=tk.Y); text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        t = list(range(1, sim['duration']+1))
        mean_curve = sim['mean_curve']
        mercado_frac = sim.get('mercado_potencial_frac', 1.0)
        mercado_nodos = len(sim.get('mercado_potencial_nodes', []))
        total_nodos = len(sim.get('population_nodes', []))
        
        text.insert("1.0", f"Total nodos: {total_nodos}, Mercado potencial: {mercado_nodos} ({mercado_frac*100:.1f}%)\n")
        text.insert(tk.END, "t\tFi_mean (fracción mercado)\tAdoptantes acumulados\n")
        for ti, val in zip(t, mean_curve):
            adoptantes = int(round(val * mercado_nodos))
            text.insert(tk.END, f"{ti}\t{val:.6f}\t{adoptantes}\n")
        def save_csv():
            path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files","*.csv")], initialfile=f"sim_{sim.get('sim_id','sim')}_t_vs_fi.csv")
            if path:
                with open(path, "w", encoding="utf8") as f:
                    f.write(f"# Total nodos: {total_nodos}, Mercado potencial: {mercado_nodos}\n")
                    f.write("t,Fi_mean,Adoptantes_acumulados\n")
                    for ti, val in zip(t, mean_curve):
                        adoptantes = int(round(val * mercado_nodos))
                        f.write(f"{ti},{val},{adoptantes}\n")
                messagebox.showinfo("Guardar", f"Tabla guardada en {path}")
        ttk.Button(win, text="Guardar tabla (CSV)", command=save_csv).pack(pady=6)

    # =========================
    # NUEVA FUNCIÓN CORREGIDA: mostrar_ultima_sim_subgrafo_corregido
    # =========================
    def mostrar_ultima_sim_subgrafo_corregido():
        sim = get_last_sim()
        if not sim:
            messagebox.showinfo("Simulación", "No hay simulaciones almacenadas.") 
            return
    
        F_sim = np.array(sim['F_sim'])
        node_list = sim.get('node_list', [])
        if F_sim.size == 0 or not node_list:
            messagebox.showinfo("Subgrafo", "No hay datos de nodos en la simulación.") 
            return

        adoption_week = sim.get('adoption_week', {})
        duration = sim.get('duration', 0)
        core_nodes = set(sim.get('core_nodes', []))
    
        # Ventana con control para seleccionar semana
        win = tk.Toplevel()
        win.title("Subgrafo por semana — Simulación")
        win.geometry("900x800")
    
        ctrl_frame = ttk.Frame(win)
        ctrl_frame.pack(fill=tk.X, padx=6, pady=6)
    
        lbl = ttk.Label(ctrl_frame, text="Semana (0...):")
        lbl.pack(side=tk.LEFT)
    
        spin_week = tk.Spinbox(ctrl_frame, from_=0, to=max(0, duration-1), width=6)
        spin_week.pack(side=tk.LEFT, padx=6)
    
        canvas_frame = ttk.Frame(win)
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
    
        fig, ax = plt.subplots(figsize=(9, 9))
        canvas_fig = FigureCanvasTkAgg(fig, master=canvas_frame)
        canvas_fig.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
        # Crear anotación para tooltip
        annot = ax.annotate("", xy=(0,0), xytext=(10,10), 
                            textcoords="offset points",
                            bbox=dict(boxstyle="round", fc="w"),
                            arrowprops=dict(arrowstyle="->"))
        annot.set_visible(False)
    
        # Variables para almacenar datos calculados
        pos = None
        G_subgraph = None  # Solo subgrafo
        node_info = {}
    
        def calculate_graph_data():
            nonlocal pos, G_subgraph, node_info
            
            # Crear grafo solo con nodos adoptados y conexiones activas
            G_subgraph = nx.Graph()
            node_info = {}
            
            # Obtener todas las semanas para construir el subgrafo completo
            adopted_all_weeks = set(core_nodes)
            for nid, week in adoption_week.items():
                if week != -1:
                    adopted_all_weeks.add(nid)
            
            # Agregar nodos adoptados
            for nid in adopted_all_weeks:
                if nid in nodes:
                    G_subgraph.add_node(nid, name=nodes[nid]['name'])
                    node_info[nid] = {
                        'name': nodes[nid]['name'],
                        'categoria': nodes[nid].get('categoria', '')
                    }
            
            # Agregar aristas activas entre nodos adoptados
            weekly_rel = sim.get('weekly_relations', [])
            all_active_edges = set()
            for week_list in weekly_rel:
                for rid in week_list:
                    if rid in edges:
                        o, d, c = edges[rid]
                        if o in adopted_all_weeks and d in adopted_all_weeks:
                            edge_tuple = tuple(sorted((o, d)))
                            all_active_edges.add(edge_tuple)
            
            for u, v in all_active_edges:
                if u in node_info and v in node_info:
                    G_subgraph.add_edge(u, v, weight=1, active=True)
        
            # Calcular layout solo para el subgrafo
            if len(G_subgraph.nodes()) > 0:
                pos = nx.spring_layout(G_subgraph, seed=42)
            else:
                pos = {}
    
        def actualizar_annot(nodo, xy):
            if nodo in node_info:
                nombre = node_info[nodo]['name']
                annot.xy = xy
                annot.set_text(f"ID: {nodo}\nNombre: {nombre}")
                annot.get_bbox_patch().set_alpha(0.95)
    
        def on_move(event):
            if event.inaxes != ax:
                if annot.get_visible():
                    annot.set_visible(False)
                    canvas_fig.draw_idle()
                return
        
            found = False
            for nodo, (x, y) in pos.items():
                if event.xdata is None or event.ydata is None:
                    continue
                dx = event.xdata - x
                dy = event.ydata - y
                if dx*dx + dy*dy < 0.008:
                    actualizar_annot(nodo, (x, y))
                    annot.set_visible(True)
                    canvas_fig.draw_idle()
                    found = True
                    break
        
            if not found and annot.get_visible():
                annot.set_visible(False)
                canvas_fig.draw_idle()
    
        def draw_for_week(week):
            ax.clear()
        
            if G_subgraph is None or pos is None or len(G_subgraph.nodes()) == 0:
                ax.text(0.5, 0.5, "No hay nodos en el subgrafo", 
                       ha='center', va='center', fontsize=12)
                ax.axis('off')
                canvas_fig.draw()
                return
        
            adopted_until_week = set(core_nodes)
            adopted_until_week |= set([nid for nid, w in adoption_week.items() 
                                       if w != -1 and w <= week])
            
            # Filtrar nodos que están adoptados hasta esta semana
            nodes_in_week = [n for n in G_subgraph.nodes() if n in adopted_until_week]
            
            # Filtrar aristas activas hasta esta semana
            weekly_rel = sim.get('weekly_relations', [])
            active_edges_until_week = set()
            for t in range(week + 1):
                if t < len(weekly_rel):
                    for rid in weekly_rel[t]:
                        if rid in edges:
                            o, d, _ = edges[rid]
                            edge_tuple = tuple(sorted((o, d)))
                            active_edges_until_week.add(edge_tuple)
            
            edges_in_week = []
            for u, v in G_subgraph.edges():
                edge_tuple = tuple(sorted((u, v)))
                if edge_tuple in active_edges_until_week:
                    edges_in_week.append((u, v))
        
            # Dibujar solo nodos y aristas del subgrafo
            if nodes_in_week:
                nx.draw_networkx_nodes(G_subgraph, pos, ax=ax, nodelist=nodes_in_week,
                                       node_color='yellow', node_size=500, alpha=0.9)
            
            if edges_in_week:
                nx.draw_networkx_edges(G_subgraph, pos, ax=ax, edgelist=edges_in_week,
                                       edge_color='red', width=2.0, alpha=0.8)
            
            # Etiquetas solo para nodos visibles
            labels = {n: n for n in nodes_in_week}
            nx.draw_networkx_labels(G_subgraph, pos, labels=labels, font_size=9, ax=ax)
        
            ax.set_title(f"Semana {week} | "
                         f"Nodos adoptados: {len(nodes_in_week)} | "
                         f"Conexiones activas: {len(edges_in_week)}",
                         fontsize=12, pad=20)
        
            ax.axis('off')
        
            nonlocal annot
            annot = ax.annotate("", xy=(0,0), xytext=(10,10), 
                                textcoords="offset points",
                                bbox=dict(boxstyle="round", fc="w"),
                                arrowprops=dict(arrowstyle="->"))
            annot.set_visible(False)
        
            canvas_fig.draw()
    
        def on_change():
            try:
                wk = int(spin_week.get())
                wk = max(0, min(wk, duration-1))
                spin_week.delete(0, tk.END)
                spin_week.insert(0, str(wk))
            except:
                wk = 0
            draw_for_week(wk)
    
        def save_jpeg():
            path = filedialog.asksaveasfilename(
                defaultextension=".jpg", 
                filetypes=[("JPEG files", "*.jpg")], 
                initialfile=f"sim_{sim.get('sim_id','sim')}_subgrafo.jpg"
            )
            if path:
                fig.savefig(path, dpi=300, bbox_inches='tight')
                messagebox.showinfo("Guardar", f"Gráfica guardada en {path}")
    
        def show_legend():
            legend_win = tk.Toplevel(win)
            legend_win.title("Leyenda del Subgrafo")
            legend_win.geometry("400x150")
        
            legend_text = (
                "LEYENDA:\n\n"
                "● Nodo amarillo: Nodo adoptado (acumulado hasta esta semana)\n"
                "--- Línea roja: Conexión activada (ACUMULADA - incluye núcleo)\n\n"
                "Nota: Solo se muestran nodos adoptados y conexiones activas.\n"
                "No se muestra grafo de fondo."
            )
        
            ttk.Label(legend_win, text=legend_text, justify=tk.LEFT).pack(
                padx=20, pady=20
            )
    
        btn_frame = ttk.Frame(ctrl_frame)
        btn_frame.pack(side=tk.RIGHT, padx=(10, 0))
    
        ttk.Button(btn_frame, text="Actualizar", command=on_change).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Leyenda", command=show_legend).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Guardar JPEG", command=save_jpeg).pack(side=tk.LEFT, padx=2)
    
        calculate_graph_data()
        canvas_fig.mpl_connect("motion_notify_event", on_move)
        draw_for_week(0)
    
        def on_closing():
            plt.close(fig)
            win.destroy()
    
        win.protocol("WM_DELETE_WINDOW", on_closing)
    # =========================
    # NUEVA FUNCIÓN: mostrar_ultima_sim_activations
    # =========================
    def mostrar_ultima_sim_activations():
        """Muestra las activaciones por paso de la última simulación"""
        sim = get_last_sim()
        if not sim:
            messagebox.showinfo("Simulación", "No hay simulaciones almacenadas.")
            return
        
        adoption_week = sim.get('adoption_week', {})
        if not adoption_week:
            messagebox.showinfo("Activaciones", "No hay datos de activaciones en la simulación.")
            return
        
        # Crear ventana
        win = tk.Toplevel()
        win.title("Activaciones por paso - Última simulación")
        win.geometry("1000x700")
        
        # Frame para controles
        ctrl_frame = ttk.Frame(win)
        ctrl_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Label(ctrl_frame, text=f"Simulación: {sim.get('sim_name', 'N/A')}").pack(side=tk.LEFT, padx=5)
        
        # Frame para tabla
        table_frame = ttk.Frame(win)
        table_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Crear Treeview con scrollbars
        tree = ttk.Treeview(table_frame, columns=('ID', 'Nombre', 'Semana Adopción', 'Estado'), 
                            show='headings', height=20)
        
        # Configurar columnas
        tree.heading('ID', text='ID Nodo')
        tree.heading('Nombre', text='Nombre Nodo')
        tree.heading('Semana Adopción', text='Semana de Adopción')
        tree.heading('Estado', text='Estado')
        
        tree.column('ID', width=150, anchor='center')
        tree.column('Nombre', width=300, anchor='w')
        tree.column('Semana Adopción', width=150, anchor='center')
        tree.column('Estado', width=150, anchor='center')
        
        # Scrollbars
        v_scrollbar = ttk.Scrollbar(table_frame, orient='vertical', command=tree.yview)
        h_scrollbar = ttk.Scrollbar(table_frame, orient='horizontal', command=tree.xview)
        tree.configure(yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set)
        
        # Grid layout
        tree.grid(row=0, column=0, sticky='nsew')
        v_scrollbar.grid(row=0, column=1, sticky='ns')
        h_scrollbar.grid(row=1, column=0, sticky='ew')
        
        table_frame.grid_rowconfigure(0, weight=1)
        table_frame.grid_columnconfigure(0, weight=1)
        
        # Llenar tabla con datos
        core_nodes = set(sim.get('core_nodes', []))
        mercado_nodes = set(sim.get('mercado_potencial_nodes', []))
        
        # Ordenar nodos por semana de adopción (primero los que adoptaron, luego los que no)
        sorted_nodes = sorted(adoption_week.items(), 
                             key=lambda x: (x[1] if x[1] != -1 else float('inf'), x[0]))
        
        for node_id, week in sorted_nodes:
            # Obtener nombre del nodo
            if node_id in nodes:
                nombre = nodes[node_id]['name']
            else:
                nombre = "N/A"
            
            # Determinar estado
            if node_id in core_nodes:
                estado = "Núcleo"
            elif week == -1:
                if node_id in mercado_nodes:
                    estado = "No adoptó (mercado)"
                else:
                    estado = "Fuera mercado"
            else:
                estado = "Adoptó"
            
            # Formatear semana
            semana_str = str(week) if week != -1 else "No adoptó"
            
            # Insertar en tabla
            tree.insert('', tk.END, values=(node_id, nombre, semana_str, estado))
        
        # Estadísticas
        stats_frame = ttk.Frame(win)
        stats_frame.pack(fill=tk.X, padx=10, pady=5)
        
        total_nodos = len(adoption_week)
        adoptaron = sum(1 for w in adoption_week.values() if w != -1)
        core_count = len(core_nodes)
        mercado_count = len(mercado_nodes)
        
        stats_text = (f"Total nodos: {total_nodos} | "
                      f"Adoptaron: {adoptaron} | "
                      f"Núcleo: {core_count} | "
                      f"Mercado potencial: {mercado_count}")
        
        ttk.Label(stats_frame, text=stats_text, font=('Arial', 10, 'bold')).pack()
        
        # Botones
        btn_frame = ttk.Frame(win)
        btn_frame.pack(fill=tk.X, padx=10, pady=10)
        
        def descargar_csv():
            """Descarga las activaciones en formato CSV"""
            path = filedialog.asksaveasfilename(
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
                initialfile=f"activaciones_{sim.get('sim_id', 'sim')}.csv"
            )
            
            if not path:
                return
            
            try:
                with open(path, 'w', newline='', encoding='utf-8') as csvfile:
                    writer = csv.writer(csvfile)
                    # Encabezado
                    writer.writerow(['ID_Nodo', 'Nombre_Nodo', 'Semana_Adopcion', 'Estado'])
                    
                    # Datos
                    for node_id, week in sorted_nodes:
                        if node_id in nodes:
                            nombre = nodes[node_id]['name']
                        else:
                            nombre = "N/A"
                        
                        if node_id in core_nodes:
                            estado = "Núcleo"
                        elif week == -1:
                            if node_id in mercado_nodes:
                                estado = "No adoptó (mercado)"
                            else:
                                estado = "Fuera mercado"
                        else:
                            estado = "Adoptó"
                        
                        semana_str = str(week) if week != -1 else "-1"
                        
                        writer.writerow([node_id, nombre, semana_str, estado])
                
                messagebox.showinfo("Éxito", f"Datos guardados en:\n{path}")
            
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo guardar el archivo:\n{str(e)}")
        
        def mostrar_por_semana():
            """Muestra distribución de adopciones por semana"""
            # Contar adopciones por semana
            semanas = {}
            for week in adoption_week.values():
                if week != -1:
                    semanas[week] = semanas.get(week, 0) + 1
            
            # Ordenar semanas
            semanas_ordenadas = sorted(semanas.items())
            
            # Crear ventana para mostrar distribución
            dist_win = tk.Toplevel(win)
            dist_win.title("Distribución por semana")
            dist_win.geometry("600x500")
            
            # Frame para tabla de distribución
            dist_frame = ttk.Frame(dist_win)
            dist_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
            
            # Treeview para distribución
            dist_tree = ttk.Treeview(dist_frame, columns=('Semana', 'Nuevos Adoptantes', 'Acumulado'), 
                                    show='headings', height=15)
            
            dist_tree.heading('Semana', text='Semana')
            dist_tree.heading('Nuevos Adoptantes', text='Nuevos Adoptantes')
            dist_tree.heading('Acumulado', text='Acumulado')
            
            dist_tree.column('Semana', width=100, anchor='center')
            dist_tree.column('Nuevos Adoptantes', width=150, anchor='center')
            dist_tree.column('Acumulado', width=150, anchor='center')
            
            # Scrollbar
            dist_scroll = ttk.Scrollbar(dist_frame, orient='vertical', command=dist_tree.yview)
            dist_tree.configure(yscrollcommand=dist_scroll.set)
            
            dist_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            dist_scroll.pack(side=tk.RIGHT, fill=tk.Y)
            
            # Calcular acumulado
            acumulado = 0
            for semana, count in semanas_ordenadas:
                acumulado += count
                dist_tree.insert('', tk.END, values=(semana, count, acumulado))
            
            # Estadísticas
            stats_text = f"Total adoptantes: {acumulado} | Semanas con adopciones: {len(semanas_ordenadas)}"
            ttk.Label(dist_win, text=stats_text, font=('Arial', 10)).pack(pady=5)
            
            # Botón para cerrar
            ttk.Button(dist_win, text="Cerrar", command=dist_win.destroy).pack(pady=10)
        
        ttk.Button(btn_frame, text="Descargar CSV", command=descargar_csv).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Ver por semana", command=mostrar_por_semana).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Cerrar", command=win.destroy).pack(side=tk.RIGHT, padx=5)

    # =========================
    # consulta_sim (análogo a consulta_opt)
    # =========================
    def consulta_sim():
        w = tk.Toplevel(); w.title("Consulta de simulaciones"); w.geometry("900x600")
        list_frame = ttk.Frame(w); list_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        lb = tk.Listbox(list_frame, width=100, height=15)
        sb = ttk.Scrollbar(list_frame, orient="vertical", command=lb.yview); lb.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y); lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        def refresh():
            lb.delete(0, tk.END)
            for i,s in enumerate(simulations):
                lb.insert(tk.END, f"{i+1}. [{s.get('sim_id')}] {s.get('sim_name')} — {s.get('timestamp')}")
        refresh()
        detail_frame = ttk.Frame(w); detail_frame.pack(padx=10, pady=5, fill=tk.BOTH, expand=True)
        detail_txt = tk.Text(detail_frame, height=10, wrap="none")
        h_scrollbar = ttk.Scrollbar(detail_frame, orient="horizontal", command=detail_txt.xview)
        v_scrollbar = ttk.Scrollbar(detail_frame, orient="vertical", command=detail_txt.yview)
        detail_txt.configure(xscrollcommand=h_scrollbar.set, yscrollcommand=v_scrollbar.set)
        h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X); v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y); detail_txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        def show_detail(evt=None):
            sel = lb.curselection()
            if not sel:
                detail_txt.config(state="normal"); detail_txt.delete("1.0", tk.END); detail_txt.config(state="disabled"); return
            s = simulations[sel[0]]
            info = json.dumps({
                "sim_id": s.get('sim_id'),
                "sim_name": s.get('sim_name'),
                "timestamp": s.get('timestamp'),
                "selected_dims": s.get('selected_dims'),
                "core_nodes": s.get('core_nodes'),
                "params": s.get('params'),
                "duration": s.get('duration'),
                "scale": s.get('scale'),
                "mercado_potencial_frac": s.get('mercado_potencial_frac', 1.0),
            }, indent=4, ensure_ascii=False)
            detail_txt.config(state="normal"); detail_txt.delete("1.0", tk.END); detail_txt.insert("1.0", info); detail_txt.config(state="disabled")
        lb.bind("<<ListboxSelect>>", show_detail)

        def mostrar():
            sel = lb.curselection()
            if not sel: messagebox.showwarning("Seleccion","Seleccione una simulación"); return
            idx = sel[0]; sim = simulations[idx]
            # mostrar gráfica:
            fig, ax = plt.subplots(figsize=(8,4))
            t = list(range(1, sim['duration']+1)); mean_curve = np.array(sim['mean_curve'])
            mercado_frac = sim.get('mercado_potencial_frac', 1.0)
            total_nodos = len(sim.get('population_nodes', []))
            mercado_nodos = len(sim.get('mercado_potencial_nodes', []))
            
            ax.plot(t, mean_curve, marker='s', linestyle='--', label=f'Simulación (media, mercado potencial={mercado_frac*100:.1f}%)')
            ax.set_xlabel(f"Tiempo ({sim.get('scale','')})"); ax.set_ylabel("Adopción (fracción del mercado potencial)")
            ax.set_title(f"{sim.get('sim_name','')} — Simulación\nTotal nodos: {total_nodos}, Mercado potencial: {mercado_nodos}"); ax.grid(True); ax.legend()
            win = tk.Toplevel(); win.title("Gráfica simulación seleccionada")
            canvas_fig = FigureCanvasTkAgg(fig, master=win); canvas_fig.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            canvas_fig.draw()
        def export_selected():
            sel = lb.curselection()
            if not sel: messagebox.showwarning("Seleccion","Seleccione una simulación"); return
            sim = simulations[sel[0]]
            path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON files","*.json")], initialfile=f"sim_{sim.get('sim_id','sim')}.json")
            if path:
                with open(path, "w", encoding="utf8") as f: json.dump(sim, f, indent=4, ensure_ascii=False)
                messagebox.showinfo("Exportar", f"Simulación exportada a {path}")

        # --- CORRECCIÓN: permitir editar simulaciones almacenadas
        def editar_sim_selected():
            sel = lb.curselection()
            if not sel: messagebox.showwarning("Seleccion","Seleccione una simulación para editar"); return
            idx = sel[0]; sim = simulations[idx]
            
            # Cargar datos en la pestaña de simulación
            # 1. ID y nombre
            entry_sim_id.delete(0, tk.END)
            entry_sim_id.insert(0, sim.get('sim_id', ''))
            
            entry_sim_name.delete(0, tk.END)
            entry_sim_name.insert(0, sim.get('sim_name', ''))
            
            # 2. Dimensiones seleccionadas
            selected_dims = sim.get('selected_dims', [])
            for i, var in enumerate(dim_vars):
                var.set(1 if (i+1) in selected_dims else 0)
            
            # 3. Nodos del núcleo
            core_nodes = sim.get('core_nodes', [])
            spin_core_n.delete(0, tk.END)
            spin_core_n.insert(0, str(len(core_nodes)))
            
            # Guardar nodos del núcleo en el atributo
            entry_sim_name.chosen_core_nodes = core_nodes.copy()
            
            # 4. Mercado potencial
            mercado_frac = sim.get('mercado_potencial_frac', 1.0)
            entry_mercado.delete(0, tk.END)
            entry_mercado.insert(0, str(mercado_frac * 100))
            
            # 5. Escala y duración
            combo_sim_scale.set(sim.get('scale', 'mesas'))
            
            entry_sim_duration.delete(0, tk.END)
            entry_sim_duration.insert(0, str(sim.get('duration', 0)))
            
            # 6. Parámetros de la simulación
            params = sim.get('params', {})
            
            # Crear una entrada especial en el combobox para estos parámetros
            param_display = f"[EDITAR] {sim.get('sim_name', '')} — p={params.get('p', 0):.4g}, q={params.get('q', 0):.4g}, α={params.get('alpha', 0):.4g}"
            
            # Actualizar valores del combobox
            current_values = list(sim_params_cb['values'])
            if param_display not in current_values:
                sim_params_cb['values'] = tuple([param_display] + list(current_values))
            
            sim_params_cb.set(param_display)
            
            # Guardar los parámetros en el atributo selected_params
            sim_params_cb.selected_params = {
                'p': params.get('p', 0.001),
                'q': params.get('q', 0.1),
                'alpha': params.get('alpha', 0.5),
                'beta': params.get('beta', 0.5)
            }
            
            # Mostrar mensaje de confirmación
            messagebox.showinfo(
                "Simulación cargada", 
                f"Simulación '{sim.get('sim_name', '')}' cargada en la pestaña de Simulación.\n"
                f"Revise los parámetros y ejecute nuevamente si lo desea."
            )
            
            # Cambiar a la pestaña de simulación
            notebook.select(frame_sim)
            
            # Cerrar ventana de consulta
            w.destroy()

        btns_frame = ttk.Frame(w); btns_frame.pack(fill=tk.X, padx=10, pady=6)
        ttk.Button(btns_frame, text="Mostrar gráfica", command=mostrar).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns_frame, text="Exportar", command=export_selected).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns_frame, text="Editar seleccionada", command=editar_sim_selected).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns_frame, text="Cerrar", command=w.destroy).pack(side=tk.RIGHT, padx=4)

    # Ejecutar loop principal
    root.mainloop()

# =========================
# Funciones auxiliares para la GUI (globales)
# =========================
def cargar_csv_series(txt_t_widget, txt_fi_widget):
    path = filedialog.askopenfilename(filetypes=[("CSV files","*.csv"),("All files","*.*")])
    if not path: return
    try:
        data = np.genfromtxt(path, delimiter=',', skip_header=0)
        if data.ndim == 1 and data.size >= 2:
            messagebox.showwarning("Error CSV", "CSV debe contener múltiples filas con columnas (t,Fi)"); return
        elif data.ndim == 2 and data.shape[1] >= 2:
            t_vals = data[:,0].tolist(); fi_vals = data[:,1].tolist()
        else:
            messagebox.showwarning("Error CSV", "CSV debe tener al menos 2 columnas (t,Fi)"); return
        txt_t_widget.delete("1.0", tk.END); txt_t_widget.insert("1.0", " ".join(map(str,t_vals)))
        txt_fi_widget.delete("1.0", tk.END); txt_fi_widget.insert("1.0", " ".join(map(str,fi_vals)))
        messagebox.showinfo("Cargado", "Series cargadas desde CSV")
    except Exception as e:
        messagebox.showwarning("Error", f"No fue posible leer el CSV: {e}")

def ejecutar_optimizacion(entry_proj_id, entry_proj, txt_t, txt_fi, combo_scale, txt_weekly_rel, entry_lambda, entry_maxiter, entry_final_weight):
    project_id = entry_proj_id.get().strip()
    if not project_id: messagebox.showwarning("Aviso", "Ingrese ID del proyecto"); return
    project_name = entry_proj.get().strip()
    if not project_name: messagebox.showwarning("Aviso", "Ingrese nombre del proyecto"); return
    t_series = parse_series(txt_t.get("1.0", tk.END))
    fi_series = parse_series(txt_fi.get("1.0", tk.END))
    weekly_input_text = txt_weekly_rel.get("1.0", tk.END)
    weekly_relations = parse_weekly_relations(weekly_input_text)
    if weekly_relations is not None:
        filtered = []
        invalid_ids = set()
        for week in weekly_relations:
            valid_week = [rid for rid in week if rid in edges]
            invalid_week = [rid for rid in week if rid not in edges]
            invalid_ids.update(invalid_week)
            filtered.append(valid_week)
        if invalid_ids:
            if not messagebox.askyesno("Relaciones inválidas", f"Se detectaron IDs de relaciones que no existen: {', '.join(sorted(invalid_ids))}\n¿Desea ignorarlas y continuar?"):
                return
        weekly_relations = filtered
    else:
        weekly_relations = None

    try: lambda_reg_val = float(entry_lambda.get())
    except: lambda_reg_val = 1e-3
    try: maxiter_val = int(entry_maxiter.get())
    except: maxiter_val = 200
    try: final_weight_val = float(entry_final_weight.get())
    except: final_weight_val = 100.0

    if not t_series or not fi_series: messagebox.showwarning("Aviso", "Proporcione las series t y Fi"); return
    if len(t_series) != len(fi_series): messagebox.showwarning("Aviso", "t y Fi deben tener la misma longitud"); return

    res = run_optimization_and_show(project_id, project_name, t_series, fi_series, combo_scale.get(),
                                    lambda_reg=lambda_reg_val, maxiter=maxiter_val,
                                    force_alpha_plus_beta_one=False,
                                    multistart_runs=40,
                                    weekly_relations=weekly_relations, final_weight=final_weight_val)
    if res is None: return
    opt_record, nueva = res
    metrics = opt_record.get("metrics", {})
    r2 = metrics.get("R2_norm", float('nan'))
    rmse = metrics.get("RMSE_norm", float('nan'))
    # ACTUALIZAR EL COMBOBOX DE PARÁMETROS EN SIMULACIÓN
    try:
        # Intenta actualizar si la interfaz está abierta
        if 'sim_params_cb' in globals() or 'sim_params_cb' in locals():
            refresh_sim_params_combobox()
    except:
        pass

    messagebox.showinfo("Resultados",
                       f"Optimización completada.\n"
                       f"Parámetros óptimos:\n"
                       f"p = {opt_record['params_opt']['p']:.6f}\n"
                       f"q = {opt_record['params_opt']['q']:.6f}\n"
                       f"α = {opt_record['params_opt']['alpha']:.6f}\n"
                       f"β = {opt_record['params_opt']['beta']:.6f}\n\n"
                       f"Métricas de ajuste:\n"
                       f"R² = {r2:.6f}\n"
                       f"RMSE = {rmse:.6f}")
    if messagebox.askyesno("Guardar en proyecto", "¿Desea agregar esta optimización al archivo del proyecto en memoria?"):
        messagebox.showinfo("Guardado", "Optimización añadida a la memoria de la aplicación (puede guardar el proyecto para persistir en disco).")

# =========================
# Ventanas de grafo / subgrafo / matriz / topología
# =========================
def abrir_ventana_grafo():
    if not nodes: messagebox.showinfo("Info", "No hay nodos para mostrar"); return
    G = nx.Graph()
    for nid in nodes: G.add_node(nid, name=nodes[nid]['name'])
    for rid, (origin, dest, c) in edges.items(): G.add_edge(origin, dest, weight=c)
    grados = dict(G.degree()); grados_vals = np.array(list(grados.values())) if grados else np.array([0])
    cmap = plt.cm.plasma; norm = plt.Normalize(vmin=min(grados_vals), vmax=max(grados_vals)) if grados_vals.size>0 else plt.Normalize(0,1)
    fig, ax = plt.subplots(figsize=(6, 6)); pos = nx.spring_layout(G, seed=42)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=list(grados_vals), cmap=cmap, node_size=500)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='gray'); nx.draw_networkx_labels(G, pos, labels={n:n for n in G.nodes()}, font_size=9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([]); plt.colorbar(sm, ax=ax, label="Grado del nodo")
    ventana = tk.Toplevel(); ventana.title("Grafo de la Red")
    canvas = FigureCanvasTkAgg(fig, master=ventana); canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    annot = ax.annotate("", xy=(0,0), xytext=(10,10), textcoords="offset points", bbox=dict(boxstyle="round", fc="w"), arrowprops=dict(arrowstyle="->"))
    annot.set_visible(False)
    def actualizar_annot(nodo, xy):
        annot.xy = xy; nombre = nodes[nodo]['name'] if nodo in nodes else ""; annot.set_text(f"ID: {nodo}\nNombre: {nombre}"); annot.get_bbox_patch().set_alpha(0.95)
    def on_move(event):
        if event.inaxes != ax:
            if annot.get_visible(): annot.set_visible(False); canvas.draw_idle()
            return
        found = False
        for nodo, (x,y) in pos.items():
            dx = event.xdata - x if event.xdata is not None else 1e6
            dy = event.ydata - y if event.ydata is not None else 1e6
            if dx*dx + dy*dy < 0.01:
                actualizar_annot(nodo, (x,y)); annot.set_visible(True); canvas.draw_idle(); found = True; break
        if not found and annot.get_visible(): annot.set_visible(False); canvas.draw_idle()
    canvas.mpl_connect("motion_notify_event", on_move)
    def save_fig():
        path = filedialog.asksaveasfilename(defaultextension='.jpg', filetypes=[('JPEG files','*.jpg')])
        if path:
            fig.savefig(path, dpi=300); messagebox.showinfo("Guardar", f"Gráfica guardada en {path}")
    ttk.Button(ventana, text="Guardar como JPEG", command=save_fig).pack(side=tk.LEFT, padx=5, pady=5)
    ttk.Button(ventana, text="Actualizar", command=lambda: (plt.close(fig), abrir_ventana_grafo())).pack(side=tk.LEFT, padx=5, pady=5)
    canvas.draw()

# =========================
# CORREGIDO: Función nueva para botón Subred - sin grafo de fondo
# =========================
def abrir_ventana_subgrafo_corregida(weekly_relations):
    if not nodes:
        messagebox.showinfo("Info", "No hay nodos para mostrar")
        return

    active_ids = set()
    if weekly_relations:
        for week in weekly_relations:
            for rid in week:
                if rid in edges:
                    active_ids.add(rid)

    # Crear grafo solo con nodos y aristas activas
    G = nx.Graph()
    added_nodes = set()
    for rid in active_ids:
        if rid in edges:
            origin, dest, c = edges[rid]
            if origin in nodes:
                G.add_node(origin, name=nodes[origin]['name'])
                added_nodes.add(origin)
            if dest in nodes:
                G.add_node(dest, name=nodes[dest]['name'])
                added_nodes.add(dest)
            G.add_edge(origin, dest, weight=c, rid=rid)

    if not added_nodes:
        messagebox.showinfo("Subgrafo", "No hay nodos en el subgrafo activo.")
        return

    pos = nx.spring_layout(G, seed=42)

    fig, ax = plt.subplots(figsize=(7, 7))

    # Dibujar solo nodos y aristas del subgrafo activo (sin grafo de fondo)
    nx.draw_networkx_nodes(G, pos, node_color='orange', node_size=700, ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color='red', width=2.5, ax=ax)
    nx.draw_networkx_labels(G, pos, labels={n: n for n in G.nodes()}, font_size=9, ax=ax)

    ax.set_title("Subgrafo activo (sin grafo de fondo)")
    ax.axis('off')

    ventana = tk.Toplevel()
    ventana.title("Subgrafo - Visualización")
    canvas = FigureCanvasTkAgg(fig, master=ventana)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # Tooltip
    annot = ax.annotate("", xy=(0, 0), xytext=(10, 10),
                        textcoords="offset points",
                        bbox=dict(boxstyle="round", fc="w"),
                        arrowprops=dict(arrowstyle="->"))
    annot.set_visible(False)

    def actualizar_annot(nodo, xy):
        annot.xy = xy
        nombre = nodes[nodo]['name'] if nodo in nodes else ""
        annot.set_text(f"ID: {nodo}\nNombre: {nombre}")
        annot.get_bbox_patch().set_alpha(0.95)

    def on_move(event):
        if event.inaxes != ax:
            if annot.get_visible():
                annot.set_visible(False)
                canvas.draw_idle()
            return
        found = False
        for nodo, (x, y) in pos.items():
            if event.xdata is None or event.ydata is None:
                continue
            dx = event.xdata - x
            dy = event.ydata - y
            if dx * dx + dy * dy < 0.005:
                actualizar_annot(nodo, (x, y))
                annot.set_visible(True)
                canvas.draw_idle()
                found = True
                break
        if not found and annot.get_visible():
            annot.set_visible(False)
            canvas.draw_idle()

    canvas.mpl_connect("motion_notify_event", on_move)

    def save_jpeg():
        path = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            filetypes=[("JPEG files", "*.jpg")],
            initialfile="subgrafo.jpg")
        if path:
            fig.savefig(path, dpi=300)
            messagebox.showinfo("Guardar", f"Gráfica guardada en {path}")

    ttk.Button(ventana, text="Guardar como JPEG", command=save_jpeg).pack(side=tk.LEFT, padx=5, pady=5)
    ttk.Button(ventana, text="Actualizar", command=lambda: (plt.close(fig), abrir_ventana_subgrafo_corregida(weekly_relations))).pack(
        side=tk.LEFT, padx=5, pady=5)

    canvas.draw()

def abrir_ventana_matriz(tipo="C"):
    if tipo == "C": tipo = "NumC"
    elif tipo == "R": tipo = "NumR"
    if not nodes: messagebox.showinfo("Info", "No hay nodos para mostrar"); return
    node_list = list(nodes.keys()); n = len(nodes); C_mat = np.zeros((n,n)); R_mat = np.zeros((n,n))
    for i, ni in enumerate(node_list):
        for j, nj in enumerate(node_list):
            for _, (origin, dest, c) in edges.items():
                if origin == nj and dest == ni:
                    C_mat[i,j] = c
                    R_mat[i,j] = calcular_rij(dest, origin)
    if tipo == "NumC":
        mat = C_mat; titulo = "Matriz C (Numérica)"
    else:
        mat = R_mat; titulo = "Matriz R (Numérica)"
    ventana = tk.Toplevel(); ventana.title(titulo)
    cols = node_list; tree = ttk.Treeview(ventana, columns=cols, show="headings", height=min(n,20))
    for col in cols: tree.heading(col, text=col); tree.column(col, width=80, anchor="center")
    for i in range(n):
        row_values = [f"{mat[i,j]:.4f}" for j in range(n)]
        tree.insert("", tk.END, values=row_values)
    vsb = ttk.Scrollbar(ventana, orient="vertical", command=tree.yview); hsb = ttk.Scrollbar(ventana, orient="horizontal", command=tree.xview)
    tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set); tree.grid(row=0, column=0, sticky="nsew"); vsb.grid(row=0, column=1, sticky="ns"); hsb.grid(row=1, column=0, sticky="ew")
    ventana.grid_rowconfigure(0, weight=1); ventana.grid_columnconfigure(0, weight=1)

def mostrar_topologia():
    if not edges: 
        messagebox.showinfo("Info", "No hay relaciones para analizar"); 
        return
    
    G = nx.Graph()
    for nid, info in nodes.items(): 
        G.add_node(nid, name=info["name"])
    for _, (origin, dest, c) in edges.items(): 
        G.add_edge(origin, dest, weight=c)
    
    N = G.number_of_nodes(); M = G.number_of_edges()
    densidad = (2*M)/(N*(N-1)) if N>1 else 0
    clustering_local = nx.clustering(G, weight='weight') if N>1 else {}
    clustering_global = nx.average_clustering(G, weight='weight') if N>1 else 0
    
    # Verificar si el grafo es conexo
    if nx.is_connected(G):
        dist_media = nx.average_shortest_path_length(G) if N>1 else float('nan')
    else:
        dist_media = "Grafo no conexo"
    
    grados = dict(G.degree()); 
    grado_max_node = max(grados, key=grados.get) if grados else "—"
    grado_max_val = grados.get(grado_max_node, 0)
    
    centralidad_grado = {n: k/(N-1) if N>1 else 0 for n, k in grados.items()}
    
    # Calcular centralidad de cercanía solo si el grafo es conexo
    if nx.is_connected(G) and N > 1:
        centralidad_cercania = nx.closeness_centrality(G)
    else:
        centralidad_cercania = {n: 0 for n in G.nodes()}
    
    centralidad_betweenness = nx.betweenness_centrality(G, weight='weight') if N>1 else {n:0 for n in G.nodes()}
    
    # Mostrar resultados en ventana
    win = tk.Toplevel()
    win.title("Topología de la red")
    win.geometry("1000x700")
    
    # Frame principal con dos paneles
    main_frame = ttk.Frame(win)
    main_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
    
    # Panel izquierdo - Métricas globales (con scroll)
    left_frame = ttk.Frame(main_frame)
    left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
    
    ttk.Label(left_frame, text="Métricas Globales de la Red", 
              font=("Arial", 12, "bold")).pack(anchor="w", pady=(0, 10))
    
    # Crear un frame con scroll para las métricas
    metrics_canvas = tk.Canvas(left_frame)
    scrollbar = ttk.Scrollbar(left_frame, orient="vertical", command=metrics_canvas.yview)
    metrics_frame = ttk.Frame(metrics_canvas)
    
    metrics_canvas.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    metrics_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    metrics_canvas.create_window((0, 0), window=metrics_frame, anchor='nw')
    
    def _on_frame_configure(event):
        metrics_canvas.configure(scrollregion=metrics_canvas.bbox("all"))
    
    metrics_frame.bind("<Configure>", _on_frame_configure)
    
    # Mostrar métricas globales
    info_global = (
        f"Nodos: {N}\n"
        f"Relaciones: {M}\n"
        f"Densidad: {densidad:.6f}\n"
        f"Clustering global: {clustering_global:.6f}\n"
        f"Distancia media: {dist_media}\n"
        f"Nodo con grado máximo: {grado_max_node} (grado: {grado_max_val})\n"
    )
    
    ttk.Label(metrics_frame, text=info_global, justify=tk.LEFT).pack(anchor="w", pady=5)
    
    # Centralidad de grado (top 10)
    ttk.Label(metrics_frame, text="Top 10 - Centralidad de Grado:", 
              font=("Arial", 10, "bold")).pack(anchor="w", pady=(10, 5))
    
    grado_text = tk.Text(metrics_frame, height=6, width=40)
    grado_scroll = ttk.Scrollbar(metrics_frame, orient="vertical", command=grado_text.yview)
    grado_text.configure(yscrollcommand=grado_scroll.set)
    grado_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    grado_text.pack(anchor="w", fill=tk.BOTH, expand=True, pady=5)
    
    for n, k in sorted(centralidad_grado.items(), key=lambda x: -x[1])[:10]:
        nombre = nodes[n]["name"] if n in nodes else "N/A"
        grado_text.insert(tk.END, f"{n} ({nombre}): {k:.4f}\n")
    grado_text.config(state="disabled")
    
    # Centralidad de cercanía (top 10)
    ttk.Label(metrics_frame, text="Top 10 - Centralidad de Cercanía:", 
              font=("Arial", 10, "bold")).pack(anchor="w", pady=(10, 5))
    
    cercania_text = tk.Text(metrics_frame, height=6, width=40)
    cercania_scroll = ttk.Scrollbar(metrics_frame, orient="vertical", command=cercania_text.yview)
    cercania_text.configure(yscrollcommand=cercania_scroll.set)
    cercania_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    cercania_text.pack(anchor="w", fill=tk.BOTH, expand=True, pady=5)
    
    for n, c in sorted(centralidad_cercania.items(), key=lambda x: -x[1])[:10]:
        nombre = nodes[n]["name"] if n in nodes else "N/A"
        cercania_text.insert(tk.END, f"{n} ({nombre}): {c:.4f}\n")
    cercania_text.config(state="disabled")
    
    # Centralidad de intermediación (top 10)
    ttk.Label(metrics_frame, text="Top 10 - Centralidad de Intermediación:", 
              font=("Arial", 10, "bold")).pack(anchor="w", pady=(10, 5))
    
    between_text = tk.Text(metrics_frame, height=6, width=40)
    between_scroll = ttk.Scrollbar(metrics_frame, orient="vertical", command=between_text.yview)
    between_text.configure(yscrollcommand=between_scroll.set)
    between_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    between_text.pack(anchor="w", fill=tk.BOTH, expand=True, pady=5)
    
    for n, b in sorted(centralidad_betweenness.items(), key=lambda x: -x[1])[:10]:
        nombre = nodes[n]["name"] if n in nodes else "N/A"
        between_text.insert(tk.END, f"{n} ({nombre}): {b:.4f}\n")
    between_text.config(state="disabled")
    
    # Panel derecho - Consulta de nodo individual (con scroll)
    right_frame = ttk.Frame(main_frame)
    right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
    
    ttk.Label(right_frame, text="Consulta de Nodo Individual", 
              font=("Arial", 12, "bold")).pack(anchor="w", pady=(0, 10))
    
    # ComboBox para seleccionar nodo
    ttk.Label(right_frame, text="Seleccione un nodo:").pack(anchor="w", pady=(0, 5))
    
    # Crear lista de nodos con formato "ID - Nombre"
    nodos_lista = [f"{nid} - {nodes[nid]['name']}" for nid in nodes.keys()]
    nodo_combo = ttk.Combobox(right_frame, values=nodos_lista, state="readonly", width=40)
    nodo_combo.pack(anchor="w", pady=(0, 10))
    
    if nodos_lista:
        nodo_combo.set(nodos_lista[0])
    
    # Frame para propiedades del nodo (con scroll)
    props_canvas = tk.Canvas(right_frame)
    props_scrollbar = ttk.Scrollbar(right_frame, orient="vertical", command=props_canvas.yview)
    props_frame = ttk.Frame(props_canvas)
    
    props_canvas.configure(yscrollcommand=props_scrollbar.set)
    props_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    props_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    props_canvas.create_window((0, 0), window=props_frame, anchor='nw')
    
    props_frame.bind("<Configure>", lambda e: props_canvas.configure(scrollregion=props_canvas.bbox("all")))
    
    # Text widget para mostrar propiedades (con scroll interno)
    props_text = tk.Text(props_frame, height=20, width=50, wrap="word")
    props_v_scrollbar = ttk.Scrollbar(props_frame, orient="vertical", command=props_text.yview)
    props_h_scrollbar = ttk.Scrollbar(props_frame, orient="horizontal", command=props_text.xview)
    props_text.configure(yscrollcommand=props_v_scrollbar.set, xscrollcommand=props_h_scrollbar.set)
    
    props_v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    props_h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
    props_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    
    def consultar_nodo():
        """Muestra las propiedades topológicas del nodo seleccionado"""
        selection = nodo_combo.get()
        if not selection:
            return
            
        # Extraer ID del nodo (parte antes del " - ")
        nid = selection.split(" - ")[0]
        
        if nid not in nodes:
            props_text.delete("1.0", tk.END)
            props_text.insert("1.0", "Nodo no encontrado")
            return
        
        # Obtener propiedades del nodo
        nombre = nodes[nid]["name"]
        categoria = nodes[nid].get("categoria", "No especificada")
        
        # Calcular propiedades topológicas específicas del nodo
        grado = grados.get(nid, 0)
        clustering_nodo = clustering_local.get(nid, 0)
        cent_grado = centralidad_grado.get(nid, 0)
        cent_cercania = centralidad_cercania.get(nid, 0)
        cent_betweenness = centralidad_betweenness.get(nid, 0)
        
        # Vecinos del nodo
        vecinos = list(G.neighbors(nid))
        num_vecinos = len(vecinos)
        
        # Información de conexiones entrantes/salientes (para grafo dirigido conceptual)
        conexiones_salientes = []
        conexiones_entrantes = []
        
        for rid, (origin, dest, c) in edges.items():
            if origin == nid:
                conexiones_salientes.append((dest, c))
            if dest == nid:
                conexiones_entrantes.append((origin, c))
        
        # Construir texto de propiedades
        props_info = f"PROPIEDADES TOPOLÓGICAS DEL NODO\n"
        props_info += "="*40 + "\n\n"
        props_info += f"ID: {nid}\n"
        props_info += f"Nombre: {nombre}\n"
        props_info += f"Categoría: {categoria}\n\n"
        
        props_info += f"MÉTRICAS DE CENTRALIDAD:\n"
        props_info += f"- Grado del nodo: {grado}\n"
        props_info += f"- Centralidad de grado: {cent_grado:.6f}\n"
        props_info += f"- Centralidad de cercanía: {cent_cercania:.6f}\n"
        props_info += f"- Centralidad de intermediación: {cent_betweenness:.6f}\n"
        props_info += f"- Coeficiente de clustering local: {clustering_nodo:.6f}\n\n"
        
        props_info += f"CONEXIONES:\n"
        props_info += f"- Número de vecinos: {num_vecinos}\n"
        props_info += f"- Conexiones salientes: {len(conexiones_salientes)}\n"
        props_info += f"- Conexiones entrantes: {len(conexiones_entrantes)}\n\n"
        
        props_info += f"VECINOS DIRECTOS:\n"
        for vecino in vecinos[:10]:  # Mostrar primeros 10 vecinos
            nombre_vecino = nodes[vecino]["name"] if vecino in nodes else "N/A"
            props_info += f"  • {vecino} ({nombre_vecino})\n"
        
        if len(vecinos) > 10:
            props_info += f"  ... y {len(vecinos) - 10} más\n"
        
        props_info += "\n"
        
        # Mostrar conexiones con pesos
        if conexiones_salientes:
            props_info += "CONEXIONES SALIENTES (origen → destino):\n"
            for dest, peso in conexiones_salientes[:5]:
                nombre_dest = nodes[dest]["name"] if dest in nodes else "N/A"
                props_info += f"  • {nid} → {dest} ({nombre_dest}): peso={peso}\n"
            if len(conexiones_salientes) > 5:
                props_info += f"  ... y {len(conexiones_salientes) - 5} más\n"
            props_info += "\n"
        
        if conexiones_entrantes:
            props_info += "CONEXIONES ENTRANTES (origen → destino):\n"
            for origin, peso in conexiones_entrantes[:5]:
                nombre_orig = nodes[origin]["name"] if origin in nodes else "N/A"
                props_info += f"  • {origin} ({nombre_orig}) → {nid}: peso={peso}\n"
            if len(conexiones_entrantes) > 5:
                props_info += f"  ... y {len(conexiones_entrantes) - 5} más\n"
        
        props_text.delete("1.0", tk.END)
        props_text.insert("1.0", props_info)
        props_text.config(state="normal")
    
    # Botón para consultar
    ttk.Button(right_frame, text="Consultar Nodo", 
               command=consultar_nodo).pack(pady=(10, 0))
    
    # Consultar el primer nodo por defecto
    if nodos_lista:
        win.after(100, consultar_nodo)
    
    # Botón para cerrar
    ttk.Button(win, text="Cerrar", command=win.destroy).pack(pady=10)

    ttk.Button(win, text="Distribución de grados", command=mostrar_distribucion_grados).pack(pady=5)

def mostrar_distribucion_grados():
    #"""Muestra un histograma con la distribución de grados de los nodos de la red"""
    if not edges:
        messagebox.showinfo("Info", "No hay relaciones para analizar")
        return
    
    # Crear grafo
    G = nx.Graph()
    for nid, info in nodes.items():
        G.add_node(nid, name=info["name"])
    for _, (origin, dest, c) in edges.items():
        G.add_edge(origin, dest, weight=c)
    
    # Calcular grados
    grados = dict(G.degree())
    grados_vals = list(grados.values())
    
    if not grados_vals:
        messagebox.showinfo("Info", "No hay grados para mostrar")
        return
    
    # Crear ventana
    win = tk.Toplevel()
    win.title("Distribución de grados de la red")
    win.geometry("900x700")
    
    # Frame principal con dos paneles
    main_frame = ttk.Frame(win)
    main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    
    # Panel superior para la gráfica
    graph_frame = ttk.Frame(main_frame)
    graph_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
    
    # Crear figura para el histograma (más grande)
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Crear histograma con bins automáticos
    n_bins = min(15, len(set(grados_vals)))  # Máximo 15 bins
    if n_bins < 2:
        n_bins = 2
    
    # Histograma
    n, bins, patches = ax.hist(grados_vals, bins=n_bins, 
                              edgecolor='black', alpha=0.7, color='#1f77b4',
                              rwidth=0.85)
    
    # Personalizar el histograma
    ax.set_xlabel("Grado del nodo", fontsize=12)
    ax.set_ylabel("Frecuencia", fontsize=12)
    ax.set_title("Distribución de grados de los nodos de la red", fontsize=14, pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Agregar etiquetas de frecuencia encima de cada barra
    for i in range(len(patches)):
        height = patches[i].get_height()
        if height > 0:  # Solo mostrar etiqueta si la barra tiene altura
            ax.text(patches[i].get_x() + patches[i].get_width()/2, height + 0.1,
                   f'{int(height)}', ha='center', va='bottom', fontsize=9)
    
    # Ajustar límites del eje Y para dar espacio a las etiquetas
    ax.set_ylim(0, max(n) * 1.15 if max(n) > 0 else 5)
    
    # Canvas para la figura
    canvas = FigureCanvasTkAgg(fig, master=graph_frame)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    canvas.draw()
    
    # Panel inferior para estadísticas y botones
    bottom_frame = ttk.Frame(main_frame)
    bottom_frame.pack(fill=tk.X, pady=(10, 0))
    
    # Frame para estadísticas
    stats_frame = ttk.LabelFrame(bottom_frame, text="Estadísticas de grados", padding=10)
    stats_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
    
    # Calcular estadísticas simples
    total_nodos = len(grados_vals)
    grado_min = min(grados_vals)
    grado_max = max(grados_vals)
    grado_promedio = sum(grados_vals) / total_nodos
    
    # Mostrar estadísticas en etiquetas
    stats_text = (
        f"Total de nodos: {total_nodos}\n"
        f"Grado mínimo: {grado_min}\n"
        f"Grado máximo: {grado_max}\n"
        f"Grado promedio: {grado_promedio:.2f}"
    )
    
    stats_label = ttk.Label(stats_frame, text=stats_text, justify=tk.LEFT, font=("Arial", 10))
    stats_label.pack(anchor=tk.W)
    
    # Frame para botones
    button_frame = ttk.Frame(bottom_frame)
    button_frame.pack(side=tk.RIGHT, fill=tk.Y)
    
    def guardar_jpeg():
        """Guarda el histograma como JPEG"""
        path = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            filetypes=[("JPEG files", "*.jpg"), ("JPEG files", "*.jpeg")],
            initialfile="distribucion_grados.jpg"
        )
        if path:
            # Asegurarse de que la extensión sea .jpg
            if not path.lower().endswith(('.jpg', '.jpeg')):
                path += '.jpg'
            
            try:
                fig.savefig(path, dpi=300, bbox_inches='tight', format='jpeg')
                messagebox.showinfo("Guardar", f"Histograma guardado exitosamente en:\n{path}")
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo guardar el archivo:\n{str(e)}")
    
    def actualizar():
        """Actualiza la gráfica"""
        plt.close(fig)
        win.destroy()
        mostrar_distribucion_grados()
    
    # Botones con colores para mejor visibilidad
    save_btn = ttk.Button(button_frame, text="Guardar como JPEG", 
                         command=guardar_jpeg, width=20)
    save_btn.pack(pady=(0, 5))
    
    refresh_btn = ttk.Button(button_frame, text="Actualizar", 
                            command=actualizar, width=20)
    refresh_btn.pack(pady=5)
    
    close_btn = ttk.Button(button_frame, text="Cerrar", 
                          command=win.destroy, width=20)
    close_btn.pack(pady=(5, 0))

# =========================
# Pantalla bienvenida
# =========================
def bienvenida():
    w = tk.Tk(); w.title("Bienvenida"); w.geometry("500x300")
    ttk.Label(w, text="Modelo de Difusión de Innovaciones\nRedes Artísticas Estáticas", font=("Arial", 16, "bold")).pack(pady=40)
    ttk.Button(w, text="Crear Nuevo Proyecto", width=30, command=lambda: (w.destroy(), main_app())).pack(pady=10)
    ttk.Button(w, text="Abrir Proyecto", width=30, command=lambda: (w.destroy(), cargar_proyecto())).pack(pady=10)
    w.mainloop()

if __name__ == "__main__":
    bienvenida()