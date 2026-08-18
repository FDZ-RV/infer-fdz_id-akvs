import pandas as pd
import polars as pl
import re

#######################################################################################################################
# function definitions
#######################################################################################################################

def common_type(dtype1: pl.DataType, dtype2: pl.DataType) -> pl.DataType:
    '''
    Infer smallest common data type.
    :param dtype1: pl.DataType
    :param dtype2: pl.DataType
    :return: pl.DataType, safe for join.
    '''
    type_rank = {
        pl.Int8: 1,
        pl.Int16: 2,
        pl.Int32: 3,
        pl.Int64: 4,
        pl.UInt8: 5,
        pl.UInt16: 6,
        pl.UInt32: 7,
        pl.UInt64: 8,
    }
    if dtype1 == dtype2:
        return dtype1
    # if both signed or unsigned, choose larger type
    if (dtype1 in (pl.Int8, pl.Int16, pl.Int32, pl.Int64) and
    dtype2 in (pl.Int8, pl.Int16, pl.Int32, pl.Int64)):
        return max((dtype1, dtype2), key=lambda t: type_rank[t])
    if (dtype1 in (pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64) and
    dtype2 in (pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64)):
        return max((dtype1, dtype2), key=lambda t: type_rank[t])
    # mixed case, go safe
    return pl.Int64

def set_join_keys(df_left: pl.DataFrame, df_right: pl.DataFrame, cols_personal: list) -> list[list[str], list[str]]:
    '''
    Define join keys (split logic between pairs voja-ja and vovo-voja).
    :param df_left: pl.DataFrame.
    :param df_right: pl.DataFrame.
    :param cols_personal: list of (personal/constant) variables to use in join keys.
    :return: list[list[str], list[str]]
    '''
    print("Set join keys...")
    cols_personal = set(cols_personal).intersection(set(df_left.columns)).intersection(set(df_right.columns))
    cols_personal = list(cols_personal)
    print("Personal keys:", cols_personal)

    cols_voja_left = [
        col for col in df_left.columns if re.fullmatch(r".+VOJA([12]?)$", col) #and col != "VSZWVOJA"
    ]
    cols_voja_left = [
        col for col in cols_voja_left if col.replace("VOJA", "JA") in df_right.columns
    ]
    cols_ja_right = [col.replace("VOJA", "JA") for col in cols_voja_left]
    cols_voja_right = [
        col for col in cols_voja_left
        if col in df_right.columns
        if col.replace("VOJA", "VOVO") in df_left.columns
    ]
    cols_vovo_left = [col.replace("VOJA", "VOVO") for col in cols_voja_right]
    keys_left = cols_personal + cols_voja_left + cols_vovo_left
    keys_right = cols_personal + cols_ja_right + cols_voja_right
    print("Done.")

    return keys_left, keys_right

def infer_ids(df_left: pl.DataFrame, df_right: pl.DataFrame, keys_left: list, keys_right: list) -> pl.DataFrame:
    '''
    Infer FDZ_ID from df_left to df_right.
    :param df_left: pl.DataFrame with FDZ_ID.
    :param df_right: pl.DataFrame.
    :param keys_left: list[str], output of set_join_keys().
    :param keys_right: list[str], output of set_join_keys().
    :return: pl.DataFrame, subset of df_right with FDZ_ID inferred.
    '''
    print("Infer FDZ_ID...")
    # add id to df_right, save copy onto which FDZ_IDs will be inferred
    df_right = df_right.with_row_index("ID")
    df_raw = df_right.clone()

    # in 2011 / if timestamp variable present, restrict duplicates to earliest entry
    if "SYDT" in df_left.columns:
        duplicates = df_left.group_by("FDZ_ID").len().filter(pl.col("len") > 1).select("FDZ_ID")
        df_left_dupl = df_left.join(duplicates, on="FDZ_ID", how="inner")
        # omit drop if SYDT all equal
        df_left_dupl = df_left_dupl.sort("FDZ_ID", "SYDT").unique("FDZ_ID", keep="first")
        df_left_uni = df_left.unique("FDZ_ID", keep="none")
        df_left = pl.concat([df_left_uni,df_left_dupl])

    # restrict df's amount of cols (save memory...)
    df_left = df_left[["FDZ_ID"] + keys_left]
    df_right = df_right[["ID"] + keys_right]

    # restrict to unique values to infer id's correctly
    unique_left = df_left.group_by(keys_left).len().filter(pl.col("len") == 1).drop("len")
    df_left = df_left.join(unique_left, on=keys_left, how="inner", join_nulls=True)
    unique_right = df_right.group_by(keys_right).len().filter(pl.col("len") == 1).drop("len")
    df_right = df_right.join(unique_right, on=keys_right, how="inner", join_nulls=True)

    # fix dtype mismatch, then join
    casts_left = []
    casts_right = []
    for left, right in zip(keys_left, keys_right):
        t1 = df_left.schema[left]
        t2 = df_right.schema[right]
        target = common_type(t1, t2)
        if t1 != target:
            casts_left.append(pl.col(left).cast(target))
        if t2 != target:
            casts_right.append(pl.col(right).cast(target))
    df_left = df_left.with_columns(casts_left)
    df_right = df_right.with_columns(casts_right)
    df_match = df_left.join(df_right, how="inner", left_on=keys_left, right_on=keys_right, join_nulls=True)

    # keep only 1:1 matches (sanity check)
    unique_FDZ_ID = df_match.group_by("FDZ_ID").len().filter(pl.col("len") == 1).select("FDZ_ID")
    unique_ID = df_match.group_by("ID").len().filter(pl.col("len") == 1).select("ID")
    df_match = df_match.join(unique_FDZ_ID, on="FDZ_ID", how="inner").join(unique_ID, on="ID", how="inner")

    # calculate complement to return for pass nr 2
    df_rest = df_raw.join(df_match.select("ID"), on="ID", how="anti").drop("ID")
    # infer FDZ_ID
    df_match = df_raw.join(df_match.select("FDZ_ID", "ID"), on="ID", how="inner").drop("ID")
    df_match = df_match.select(["FDZ_ID", pl.exclude("FDZ_ID")])
    print("Done.")

    return df_match, df_rest

def full_infer_pipe(df_left: pl.DataFrame, df_right:pl.DataFrame) -> pl.DataFrame:
    '''
    Infers FDZ_ID from df_left to df_right using three passes with iteratively relaxed keys.
    :param df_left: pl.DataFrame with FDZ_ID.
    :param df_right: pl.DataFrame.
    :return: pl.DataFrame, subset of df_right with inferred FDZ_IDs.
    '''
    if "BYZ1" in df_right.columns:
        df_right = df_right.rename({"BYZ1": "BY1Z"})

    # recode VSZWJA, VSZWVOJA in 2004 to match format in newer datasets
    if df_right["JA"].item(0) == 2004:
        df_right = df_right.with_columns(
            VSZWJA= pl.when(pl.col("VSZWJA").is_between(1,2)).then(1).otherwise(pl.col("VSZWJA")),
            VSZWVOJA=pl.when(pl.col("VSZWVOJA").is_between(1, 2)).then(1).otherwise(pl.col("VSZWVOJA"))
            )

    # pass 1, use stable + unstable demographic keys
    print("Pass nr. 1:")
    cols_personal = [
        "GBJA", "GBMO", "GEVS", "BY1", "BY1Z", "VSKN", 'PLSC', 'WHOT', 'WHOT_BLAND', 'WHOT_REGBEZ', 'WHOT_KREIS',
        'SAVS'
    ]
    keys_left, keys_right = set_join_keys(df_left, df_right, cols_personal)
    res_1, df_right_new = infer_ids(df_left, df_right, keys_left, keys_right)

    # pass 2, use only stable demographic keys + nationality
    print("Pass nr. 2")
    cols_personal = ["GBJA", "GBMO", "GEVS", "BY1", "BY1Z", "VSKN", "SAVS"]
    df_left_new = df_left.join(res_1.select("FDZ_ID"), on="FDZ_ID", how="anti")
    keys_left, keys_right = set_join_keys(df_left_new, df_right_new, cols_personal)
    res_2, df_right_new = infer_ids(df_left_new, df_right_new, keys_left, keys_right)

    # pass 3, use only stable demographic keys + regional indicators
    print("Pass nr. 3")
    cols_personal = ["GBJA", "GBMO", "GEVS", "BY1", "BY1Z", "VSKN", 'PLSC', 'WHOT', 'WHOT_BLAND', 'WHOT_REGBEZ',
                     'WHOT_KREIS']
    df_left_new = df_left_new.join(res_2.select("FDZ_ID"), on="FDZ_ID", how="anti")
    keys_left, keys_right = set_join_keys(df_left_new, df_right_new, cols_personal)
    res_3, df_right_new = infer_ids(df_left_new, df_right_new, keys_left, keys_right)

    # pass 4, use only stable demographic keys
    print("Pass nr. 4:")
    cols_personal = ["GBJA", "GBMO", "GEVS", "BY1", "BY1Z", "VSKN"]
    df_left_new = df_left_new.join(res_3.select("FDZ_ID"), on="FDZ_ID", how="anti")
    keys_left, keys_right = set_join_keys(df_left_new, df_right_new, cols_personal)
    res_4, _ = infer_ids(df_left_new, df_right_new, keys_left, keys_right)

    # patch together
    df_left = pl.concat([res_1, res_2, res_3, res_4])

    return df_left

#######################################################################################################################
# run
#######################################################################################################################

def run():
    # load data
    df_left = pl.read_parquet(r"D:\projects\0600\akvs\akvs_2011.parquet")

    # run inference
    for year in range(2010, 2003, -1):
        df_right = pl.read_parquet(f"D:/projects/0600/akvs/akvs_{year}.parquet")
        df_left = full_infer_pipe(df_left, df_right)
        print(f"Inferred FDZ_IDs for AKVS {year}: {df_left.height}")

    return df_left
