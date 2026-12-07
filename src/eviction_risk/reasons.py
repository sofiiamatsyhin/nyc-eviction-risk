"""Plain-language reasons for model features, shared by scoring and the web app."""

# How each feature is described to an outreach worker. `{v}` is the raw value.
REASONS = {
    "prior_evictions_8q": "{v:.0f} eviction{s} executed here in the last 2 years",
    "prior_evictions_4q": "{v:.0f} eviction{s} executed here in the last year",
    "prior_evictions_8q_per_unit": "eviction history high for building size",
    "c311_heat_4q": "{v:.0f} heat/hot water complaints in the last year",
    "c311_heat_1q": "{v:.0f} heat/hot water complaints last quarter",
    "c311_heat_4q_per_unit": "heat/hot water complaints high for building size",
    "c311_heat_trend": "heat/hot water complaints rising",
    "c311_other_4q": "{v:.0f} other housing complaints in the last year",
    "c311_other_1q": "{v:.0f} other housing complaints last quarter",
    "c311_other_4q_per_unit": "housing complaints high for building size",
    "viol_C_4q": "{v:.0f} immediately hazardous (class C) violations in the last year",
    "viol_C_1q": "{v:.0f} class C violations last quarter",
    "viol_C_4q_per_unit": "hazardous violations high for building size",
    "viol_B_4q": "{v:.0f} hazardous (class B) violations in the last year",
    "viol_A_4q": "{v:.0f} non-hazardous (class A) violations in the last year",
    "viol_total_4q": "{v:.0f} HPD violations in the last year",
    "viol_total_4q_per_unit": "violations high for building size",
    "tract_eviction_rate_4q": "neighborhood eviction rate is elevated",
    "tract_heat_rate_4q": "neighborhood heat complaint rate is elevated",
    "tract_viol_rate_4q": "neighborhood violation rate is elevated",
    "acs_rent_burden_50": "{v:.0%} of renters in this tract pay 50%+ of income on rent",
    "owner_portfolio_size": "owner holds {v:.0f} buildings in the city",
    "owner_is_llc": "owned by an LLC",
    "unitsres": "large building ({v:.0f} apartments)",
    "yearbuilt": "built in {v:.0f} (older housing stock)",
    "numfloors": "{v:.0f}-story building",
    "assess_per_unit": "low assessed value per unit (${v:,.0f})",
    "boro": "borough-level eviction pattern",
    "bldg_class_group": "building type (walk-up / elevator / mixed-use)",
    "owner_is_public": "public housing ownership",
    "quarter_of_year": "seasonal pattern for this quarter",
    "viol_other_4q": "{v:.0f} other HPD violations in the last year",
}


def describe(feature: str, value) -> str:
    tmpl = REASONS.get(feature, feature.replace("_", " "))
    try:
        return tmpl.format(v=value, s="" if value == 1 else "s")
    except (ValueError, TypeError):
        return tmpl
