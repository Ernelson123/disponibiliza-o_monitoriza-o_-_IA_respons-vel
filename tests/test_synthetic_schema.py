# tests/test_synthetic_schema.py
def test_synthetic_matches_real_schema():
    """Ensure synthetic data has the same schema as the real IBM dataset."""
    from churn.data import DatasetLoader
    from churn.config import DATA_DIR
    
    # Carregar dataset real (se existir)
    real_path = DATA_DIR / "raw" / "telco_churn.csv"
    if not real_path.exists():
        import pytest
        pytest.skip("Real dataset not available (expected in CI)")
    
    df_real = DatasetLoader.load(real_path)
    
    # Gerar sintético
    from scripts.generate_synthetic import generate_synthetic_dataset
    from pathlib import Path
    import tempfile
    
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    
    try:
        df_synth = generate_synthetic_dataset(output_path=tmp_path, n=100)
        
        # Validar que as colunas são idênticas
        assert set(df_real.columns) == set(df_synth.columns), \
            f"Schema mismatch: {set(df_real.columns) ^ set(df_synth.columns)}"
        
        # Validar que os tipos são compatíveis
        for col in df_real.columns:
            assert df_real[col].dtype == df_synth[col].dtype or \
                   (pd.api.types.is_numeric_dtype(df_real[col]) and pd.api.types.is_numeric_dtype(df_synth[col])), \
                f"Type mismatch in {col}: {df_real[col].dtype} vs {df_synth[col].dtype}"
    finally:
        tmp_path.unlink()